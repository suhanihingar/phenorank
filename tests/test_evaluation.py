import json
import zipfile

import numpy as np
import pytest

from phenorank.analysis import gini, specificity_split, subsample_terms
from phenorank.cases import Case, SimulationConfig, load_phenopackets, simulate
from phenorank.evaluation import evaluate, series_stem, summarize
from phenorank.metrics import (bootstrap_mean_ci, expected_rank, expected_rr, paired_bootstrap_diff, rank_counts,
                               topk_prob)
from phenorank.rankers import build_rankers


# ---------------------------------------------------------------- metrics
def test_rank_counts_with_ties():
    s = np.array([3.0, 5.0, 3.0, 1.0, 3.0])
    assert rank_counts(s, 0) == (1, 2)
    assert rank_counts(s, 1) == (0, 0)


def test_tie_aware_metrics_match_enumeration():
    for g in range(4):
        for e in range(5):
            ranks = np.arange(g + 1, g + e + 2)
            assert expected_rank(g, e) == pytest.approx(ranks.mean())
            assert expected_rr(g, e) == pytest.approx((1 / ranks).mean())
            for k in (1, 3, 5):
                assert topk_prob(g, e, k) == pytest.approx((ranks <= k).mean())


def test_bootstrap_ci_contains_mean_and_clusters_widen():
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(30), 10)
    vals = np.repeat(rng.random(30), 10) + rng.normal(0, 0.01, 300)  # strongly clustered
    m, lo, hi = bootstrap_mean_ci(vals, None, n_boot=500)
    mc, loc, hic = bootstrap_mean_ci(vals, groups, n_boot=500)
    assert lo <= m <= hi and loc <= mc <= hic
    assert (hic - loc) > 2 * (hi - lo)  # ignoring clustering understates uncertainty


def test_paired_bootstrap_detects_difference():
    a = np.linspace(0, 1, 200)
    res = paired_bootstrap_diff(a + 0.1, a, n_boot=500)
    assert res["diff"] == pytest.approx(0.1) and res["lo"] > 0 and res["p"] < 0.01


def test_gini():
    assert gini(np.ones(10)) == pytest.approx(0)
    assert gini(np.r_[np.zeros(99), 1.0]) == pytest.approx(0.99)


def test_series_stem():
    assert series_stem("Developmental and epileptic encephalopathy 96") == "developmental and epileptic encephalopathy"
    assert series_stem("Intellectual developmental disorder, autosomal recessive 13") == \
        "intellectual developmental disorder, autosomal recessive"
    assert series_stem("Sotos syndrome") == "sotos syndrome"


# ---------------------------------------------------------------- simulation
def test_in_sample_queries_come_from_annotations(kb):
    cases = simulate(kb, SimulationConfig(protocol="in_sample", n_terms=2, min_annotations=1),
                     np.arange(kb.n_diseases), seed=1)
    for c in cases:
        assert set(c.observed) <= set(kb.profiles[c.target])
        assert c.override is None and c.protocol.startswith("in_sample")


def test_strict_held_out_never_leaks_query_terms(kb):
    for seed in range(20):
        cases = simulate(kb, SimulationConfig(protocol="held_out", n_terms=3, hide_fraction=0.5),
                         np.arange(kb.n_diseases), seed=seed)
        for c in cases:
            visible = c.override[c.target]
            assert not set(c.observed) & set(visible)
            assert set(c.observed) <= set(kb.profiles[c.target])
            assert "held_out_strict" in c.protocol


def test_noise_terms_are_unrelated(kb):
    cases = simulate(kb, SimulationConfig(protocol="in_sample", n_terms=1, noise=1),
                     np.array([kb.dindex["OMIM:000003"]]), seed=3)
    closure = set(kb.closure_terms(cases[0].target).tolist())
    extra = [t for t in cases[0].observed if t not in kb.profiles[cases[0].target]]
    assert len(extra) == 1 and extra[0] not in closure


def test_imprecision_moves_to_parent(kb, onto):
    d1 = kb.dindex["OMIM:000001"]
    cases = simulate(kb, SimulationConfig(protocol="in_sample", n_terms=2, imprecision=1.0), np.array([d1]), seed=0)
    for t in cases[0].observed:
        assert any(onto.is_ancestor(t, x) and t != x for x in kb.profiles[d1])


# ---------------------------------------------------------------- phenopackets
def _pp(pid, disease, feats):
    return {"id": pid, "phenotypicFeatures": [{"type": {"id": t}, **({"excluded": True} if ex else {})}
                                              for t, ex in feats],
            "interpretations": [{"diagnosis": {"disease": {"id": disease}}}]}


def test_phenopackets_leave_publication_out(kb, tmp_path):
    z = tmp_path / "pp.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("v/a/PMID_1_p1.json", json.dumps(_pp("PMID_1_p1", "OMIM:000001",
                                                         [("HP:1000003", False), ("HP:1000011", True)])))
        zf.writestr("v/b/PMID_9_p2.json", json.dumps(_pp("PMID_9_p2", "OMIM:000002", [("HP:1000004", False)])))
        zf.writestr("v/c/PMID_5_p3.json", json.dumps(_pp("PMID_5_p3", "OMIM:999999", [("HP:1000004", False)])))
    cases, st = load_phenopackets(kb, z, leave_publication_out=True)
    assert st["kept"] == 2 and st["disease_not_in_kb"] == 1
    c1 = next(c for c in cases if c.case_id == "PMID_1_p1")
    assert c1.excluded == [kb.ontology.index["HP:1000011"]]
    # focal seizure supported only by PMID:1 -> removed; hypotonia also cited by OMIM -> kept
    kept = c1.override[c1.target]
    assert kb.ontology.index["HP:1000003"] not in kept and kb.ontology.index["HP:1000005"] in kept
    c2 = next(c for c in cases if c.case_id == "PMID_9_p2")
    assert c2.override is None
    naive, _ = load_phenopackets(kb, z, leave_publication_out=False)
    assert all(c.override is None for c in naive)


# ---------------------------------------------------------------- evaluation loop
def test_evaluate_and_summarize(kb):
    R = build_rankers(kb)
    cases = simulate(kb, SimulationConfig(protocol="in_sample", n_terms=2, min_annotations=1),
                     np.arange(kb.n_diseases), seed=0)
    df, tops = evaluate(R, cases, kb, top_n=3, condition="t")
    assert len(df) == len(cases) * len(R)
    assert set(tops) == set(R) and tops["resnik"].shape == (len(cases), 3)
    assert df["top10"].between(0, 1).all() and (df["rank"] >= 1).all()
    s = summarize(df, n_boot=50)
    assert set(s["method"]) == set(R)
    assert (s["top1_lo"] <= s["top1"] + 1e-12).all()


def test_analysis_helpers(kb):
    c = Case("x", 0, observed=[kb.ontology.index[t] for t in ("HP:1000001", "HP:1000002", "HP:1000003", "HP:1000012")])
    low, high = specificity_split([c], kb)
    assert len(low[0].observed) == len(high[0].observed) == 2
    assert kb.ic[low[0].observed].mean() <= kb.ic[high[0].observed].mean()
    sub = subsample_terms([c], 0.25, seed=0)
    assert len(sub[0].observed) == 1
