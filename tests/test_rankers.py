import itertools

import numpy as np
import pytest

from phenorank.rankers import RANKERS, Query, build_rankers, prepare_query


def ids(kb, *curies):
    return [kb.ontology.index[c] for c in curies]


def brute_force_resnik(kb, q, d):
    """Reference implementation: explicit pairwise MICA over all term pairs."""
    onto = kb.ontology
    vals = []
    for t in q:
        best = 0.0
        for x in kb.profiles[d]:
            common = set(onto.ancestors(t).tolist()) & set(onto.ancestors(x).tolist())
            best = max(best, max(kb.ic[a] for a in common))
        vals.append(best)
    return np.mean(vals)


def brute_force_bma(kb, q, d):
    onto = kb.ontology

    def sim(a, b):
        common = set(onto.ancestors(a).tolist()) & set(onto.ancestors(b).tolist())
        return max(kb.ic[c] for c in common)
    prof = list(kb.profiles[d])
    q2d = np.mean([max(sim(t, x) for x in prof) for t in q])
    d2q = np.mean([max(sim(x, t) for t in q) for x in prof])
    return 0.5 * (q2d + d2q)


def test_prepare_query_resolves_and_cleans(kb):
    q = prepare_query(kb, ["HP:1000002", "HP:1000003", "HP:0000005", "HP:4242424", "HP:1999002"])
    assert q.observed == ids(kb, "HP:1000003")  # Seizure redundant w/ Focal; alt id dup
    assert any("unknown" in w for w in q.warnings)
    assert any("not under Phenotypic abnormality" in w for w in q.warnings)
    q2 = prepare_query(kb, ["HP:1000002", "HP:1000003"], remove_redundant=False)
    assert len(q2.observed) == 2


@pytest.mark.parametrize("terms", [
    ("HP:1000003",), ("HP:1000004", "HP:1000012"), ("HP:1000005", "HP:1000011"), ("HP:1000001",),
])
def test_resnik_matches_brute_force(kb, terms):
    q = Query(observed=ids(kb, *terms))
    R = build_rankers(kb, ["resnik", "resnik_bma"])
    s, sb = R["resnik"].score(q), R["resnik_bma"].score(q)
    for d in range(kb.n_diseases):
        assert s[d] == pytest.approx(brute_force_resnik(kb, q.observed, d))
        assert sb[d] == pytest.approx(brute_force_bma(kb, q.observed, d))


def test_simgic_bounds_and_identity(kb):
    r = build_rankers(kb, ["simgic"])["simgic"]
    d3 = kb.dindex["OMIM:000003"]
    q = Query(observed=list(kb.profiles[d3]))
    s = r.score(q)
    assert s[d3] == pytest.approx(1.0)
    assert np.all((s >= 0) & (s <= 1 + 1e-12))


def test_overlap_baselines_ignore_ontology(kb):
    R = build_rankers(kb, ["overlap", "ic_overlap"])
    q = Query(observed=ids(kb, "HP:1000002"))  # Seizure: only D4 has it *directly*
    s = R["overlap"].score(q)
    assert s[kb.dindex["OMIM:000004"]] == 1 and s.sum() == 1
    assert R["ic_overlap"].score(q).argmax() == kb.dindex["OMIM:000004"]


def test_ontology_methods_credit_related_terms(kb):
    # A febrile seizure patient: D2 is the right answer; D1 (focal seizure) shares "Seizure"
    q = Query(observed=ids(kb, "HP:1000004", "HP:1000012"))
    for name in ("resnik", "resnik_bma", "simgic", "lr"):
        s = build_rankers(kb, [name])[name].score(q)
        assert s.argmax() == kb.dindex["OMIM:000002"], name
    # focal-seizure disease gets partial credit via the shared ancestor "Seizure" ...
    q1 = Query(observed=ids(kb, "HP:1000004"))
    d1, d3 = kb.dindex["OMIM:000001"], kb.dindex["OMIM:000003"]
    for name in ("resnik", "resnik_bma", "simgic"):
        s = build_rankers(kb, [name])[name].score(q1)
        assert s[d1] > s[d3], name
    # ... which exact-overlap cannot see
    assert build_rankers(kb, ["overlap"])["overlap"].score(q1)[d1] == 0


def test_lr_excluded_terms_penalise(kb):
    r = build_rankers(kb, ["lr"])["lr"]
    base = Query(observed=ids(kb, "HP:1000012"))
    with_exc = Query(observed=ids(kb, "HP:1000012"), excluded=ids(kb, "HP:1000011"))
    d3, d2 = kb.dindex["OMIM:000003"], kb.dindex["OMIM:000002"]
    s0, s1 = r.score(base), r.score(with_exc)
    assert s1[d3] < s0[d3]               # skeletal dysplasia has scoliosis -> penalised
    assert s1[d2] >= s0[d2]  # absence of a feature D2 lacks is (weak) evidence for D2


def test_lr_more_specific_patient_term(kb):
    """Patient term below a disease annotation still gets positive evidence."""
    r = build_rankers(kb, ["lr"])["lr"]
    q = Query(observed=ids(kb, "HP:1000003"))  # focal seizure; D4 annotated with Seizure only
    s = r.score(q)
    assert s[kb.dindex["OMIM:000004"]] > s[kb.dindex["OMIM:000003"]]


@pytest.mark.parametrize("name", list(RANKERS))
def test_override_equals_rebuilt_profile(kb, name):
    """Scoring a disease via an override must match scoring it natively."""
    r = build_rankers(kb, [name])[name]
    d1 = kb.dindex["OMIM:000001"]
    prof = kb.profiles[d1]
    for combo in itertools.combinations(range(len(kb.ontology)), 2):
        q = Query(observed=[t for t in combo if kb.phenotype_mask[t]])
        if not q.observed:
            continue
        native = r.score(q)[d1]
        via_override = r.score(q, overrides={d1: dict(prof)})[d1]
        assert via_override == pytest.approx(native), (name, combo)


@pytest.mark.parametrize("name", list(RANKERS))
def test_empty_override_and_empty_query(kb, name):
    r = build_rankers(kb, [name])[name]
    q = Query(observed=[kb.ontology.index["HP:1000003"]])
    s = r.score(q, overrides={0: {}})
    assert np.isfinite(s).all()
    assert np.all(r.score(Query(observed=[])) == 0)


def test_rank_and_explain(kb):
    r = build_rankers(kb, ["resnik"])["resnik"]
    q = prepare_query(kb, ["HP:1000004", "HP:1000012"])
    res = r.rank(q, top=2)
    assert res[0]["disease_id"] == "OMIM:000002" and res[0]["rank"] == 1
    ex = r.explain(q, kb.dindex["OMIM:000001"])
    assert ex[0]["common_ancestor"].startswith("HP:1000002")  # febrile vs focal -> Seizure


def test_unknown_ranker(kb):
    with pytest.raises(ValueError):
        build_rankers(kb, ["nope"])
