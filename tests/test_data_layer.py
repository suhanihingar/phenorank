import numpy as np
import pytest

from phenorank.annotations import parse_frequency, read_hpoa
from phenorank.data import sha256, verify, write_manifest


def test_obo_parsing(onto):
    assert onto.version == "hp/releases/test"
    assert "HP:1000099" not in onto.index  # obsolete dropped
    assert len(onto) == 12
    assert ("Epileptic seizure", "EXACT") in onto.synonyms[onto.index["HP:1000002"]]


def test_resolve_aliases(onto):
    seizure = onto.index["HP:1000002"]
    assert onto.resolve("HP:1999002") == seizure  # alt_id
    assert onto.resolve("HP:1000099") == seizure  # obsolete -> replaced_by
    assert onto.resolve("HP:7777777") is None


def test_ancestors_and_multiple_inheritance(onto):
    ss = onto.index["HP:1000012"]
    anc = {onto.ids[i] for i in onto.ancestors(ss)}
    assert anc == {"HP:1000012", "HP:1000010", "HP:1000020", "HP:0000118", "HP:0000001"}
    assert onto.is_ancestor(onto.index["HP:0000118"], ss)
    assert not onto.is_ancestor(ss, onto.index["HP:0000118"])
    desc = {onto.ids[i] for i in onto.descendants(onto.index["HP:1000002"])}
    assert desc == {"HP:1000002", "HP:1000003", "HP:1000004"}


def test_subtree_mask_excludes_inheritance(onto):
    mask = onto.subtree_mask()
    assert not mask[onto.index["HP:0000005"]]
    assert mask[onto.index["HP:1000003"]]


@pytest.mark.parametrize("raw,expected", [
    ("HP:0040280", 1.0), ("HP:0040283", 0.17), ("3/4", 0.75), ("0/5", 0.0), ("50%", 0.5),
    ("", 0.5), ("weird", 0.5), ("1/0", 0.5),
])
def test_parse_frequency(raw, expected):
    assert parse_frequency(raw, 0.5) == pytest.approx(expected)


def test_read_hpoa(data_dir):
    meta, ann = read_hpoa(data_dir / "phenotype.hpoa")
    assert meta["version"] == "2099-01-01"
    assert len(ann) == 10
    assert ann[1].references == ("PMID:1", "OMIM:000001")
    assert any(a.negated for a in ann)


def test_knowledge_base_filters(kb, onto):
    assert kb.disease_ids == ["OMIM:000001", "OMIM:000002", "OMIM:000003", "OMIM:000004"]
    d4 = kb.dindex["OMIM:000004"]
    assert list(kb.profiles[d4]) == [onto.index["HP:1000002"]]  # alt_id resolved, 0/5 dropped
    d3 = kb.dindex["OMIM:000003"]
    assert onto.index["HP:1000002"] not in kb.profiles[d3]  # NOT annotation dropped
    assert kb.meta["dropped_negated"] == "1"


def test_closure_and_information_content(kb, onto):
    seizure, root_pa = onto.index["HP:1000002"], onto.index["HP:0000118"]
    # Seizure is implied for D1 (focal), D2 (febrile), D4 (direct) -> 3/4 diseases
    assert kb.term_count[seizure] == 3
    assert kb.ic[seizure] == pytest.approx(-np.log(3 / 4))
    assert kb.ic[root_pa] == pytest.approx(0.0)
    # IC never decreases going down the ontology
    for t in range(len(onto)):
        for p in onto.parents[t]:
            assert kb.ic[t] >= kb.ic[p] - 1e-12


def test_propagated_frequency_is_max(kb, onto):
    d1 = kb.dindex["OMIM:000001"]
    nervous = onto.index["HP:1000001"]
    col = kb.mats.fup_csc[:, nervous].toarray().ravel()
    assert col[d1] == pytest.approx(0.895)  # max(focal 0.895, hypotonia 0.75)


def test_manifest_roundtrip(data_dir, tmp_path):
    urls = {"hp.obo": "x", "phenotype.hpoa": "y"}
    path = write_manifest(data_dir, urls)
    assert verify(data_dir, path) == []
    assert len(sha256(data_dir / "hp.obo")) == 64
