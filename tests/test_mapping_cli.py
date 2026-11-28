from phenorank.cli import main
from phenorank.mapping import PhenotypeMapper, normalize


def test_normalize():
    assert normalize("Seizures!") == "seizure"
    assert normalize("Abnormalities of  the Bones") == "abnormality of the bone"
    assert normalize("Scoliosis") == "scoliosis"


def test_exact_and_synonym(onto):
    m = PhenotypeMapper(onto)
    assert m.map("seizures")[0].term_id == "HP:1000002"
    hit = m.map("low muscle tone")[0]
    assert hit.term_id == "HP:1000005" and hit.method == "exact"
    assert m.map("Fits")[0].score < 1.0  # RELATED synonym scores lower


def test_curie_and_non_phenotype(onto):
    m = PhenotypeMapper(onto)
    assert m.map("HP:1999002")[0].term_id == "HP:1000002"
    assert m.map("HP:0000005") == []  # mode of inheritance is not a phenotype


def test_fuzzy(onto):
    m = PhenotypeMapper(onto)
    hits = m.map("short statue")
    assert hits and hits[0].term_id == "HP:1000012" and hits[0].method == "fuzzy"
    assert m.map("") == []


def test_cli_rank_and_map(data_dir, capsys):
    assert main(["rank", "febrile seizures", "short stature", "--data", str(data_dir), "--method", "resnik",
                 "--explain", "--top", "2"]) == 0
    out = capsys.readouterr().out
    assert "OMIM:000002" in out.splitlines()[2]
    assert main(["map", "seizures", "--data", str(data_dir)]) == 0
    assert "HP:1000002" in capsys.readouterr().out
