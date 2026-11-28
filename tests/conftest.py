"""Tiny hand-built ontology + annotations used across tests.

    All (HP:0000001)
    ├── Phenotypic abnormality (HP:0000118)
    │   ├── Nervous (HP:1000001)
    │   │   ├── Seizure (HP:1000002)
    │   │   │   ├── Focal seizure (HP:1000003)
    │   │   │   └── Febrile seizure (HP:1000004)
    │   │   └── Hypotonia (HP:1000005)
    │   ├── Skeletal (HP:1000010)
    │   │   ├── Scoliosis (HP:1000011)
    │   │   └── Short stature (HP:1000012)   (also is_a Growth)
    │   └── Growth (HP:1000020)
    │       └── Short stature (HP:1000012)
    └── Mode of inheritance (HP:0000005)  -- not a phenotype
"""

from __future__ import annotations

import textwrap

import pytest

from phenorank.annotations import read_hpoa
from phenorank.knowledge_base import KnowledgeBase
from phenorank.ontology import Ontology

OBO = textwrap.dedent("""\
    format-version: 1.2
    data-version: hp/releases/test

    [Term]
    id: HP:0000001
    name: All

    [Term]
    id: HP:0000118
    name: Phenotypic abnormality
    is_a: HP:0000001 ! All

    [Term]
    id: HP:0000005
    name: Mode of inheritance
    is_a: HP:0000001 ! All

    [Term]
    id: HP:1000001
    name: Abnormality of the nervous system
    is_a: HP:0000118

    [Term]
    id: HP:1000002
    name: Seizure
    synonym: "Epileptic seizure" EXACT []
    synonym: "Fits" RELATED []
    alt_id: HP:1999002
    is_a: HP:1000001

    [Term]
    id: HP:1000003
    name: Focal-onset seizure
    is_a: HP:1000002

    [Term]
    id: HP:1000004
    name: Febrile seizure
    is_a: HP:1000002

    [Term]
    id: HP:1000005
    name: Hypotonia
    synonym: "Low muscle tone" EXACT []
    is_a: HP:1000001

    [Term]
    id: HP:1000010
    name: Abnormality of the skeleton
    is_a: HP:0000118

    [Term]
    id: HP:1000011
    name: Scoliosis
    is_a: HP:1000010

    [Term]
    id: HP:1000020
    name: Growth abnormality
    is_a: HP:0000118

    [Term]
    id: HP:1000012
    name: Short stature
    synonym: "Small stature" EXACT []
    is_a: HP:1000010
    is_a: HP:1000020

    [Term]
    id: HP:1000099
    name: Old seizure term
    is_obsolete: true
    replaced_by: HP:1000002

    [Typedef]
    id: part_of
    name: part of
    """)

HEADER = "database_id\tdisease_name\tqualifier\thpo_id\treference\tevidence\tonset\tfrequency\tsex\tmodifier\taspect\tbiocuration"
ROWS = [
    # D1: focal epilepsy with hypotonia
    ("OMIM:000001", "Focal epilepsy syndrome", "", "HP:1000003", "PMID:1", "PCS", "", "HP:0040281"),
    ("OMIM:000001", "Focal epilepsy syndrome", "", "HP:1000005", "PMID:1;OMIM:000001", "TAS", "", "3/4"),
    # D2: febrile seizures + short stature
    ("OMIM:000002", "Febrile seizure disorder 2", "", "HP:1000004", "PMID:2", "PCS", "", ""),
    ("OMIM:000002", "Febrile seizure disorder 2", "", "HP:1000012", "PMID:2", "PCS", "", "50%"),
    # D3: skeletal dysplasia
    ("OMIM:000003", "Skeletal dysplasia", "", "HP:1000011", "PMID:3", "PCS", "", ""),
    ("OMIM:000003", "Skeletal dysplasia", "", "HP:1000012", "PMID:3", "PCS", "", "HP:0040280"),
    ("OMIM:000003", "Skeletal dysplasia", "NOT", "HP:1000002", "PMID:3", "PCS", "", ""),
    # D4: generic neuro (only general term) -- uses alt_id
    ("OMIM:000004", "Nonspecific neurological disorder", "", "HP:1999002", "PMID:4", "PCS", "", ""),
    # Orphanet duplicate (filtered when databases=("OMIM",))
    ("ORPHA:1", "Febrile seizure disorder", "", "HP:1000004", "PMID:2", "PCS", "", ""),
    # zero frequency annotation is dropped
    ("OMIM:000004", "Nonspecific neurological disorder", "", "HP:1000011", "PMID:4", "PCS", "", "0/5"),
]


@pytest.fixture(scope="session")
def data_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("data")
    (d / "hp.obo").write_text(OBO)
    lines = ["#description: test", "#version: 2099-01-01", HEADER]
    for r in ROWS:
        lines.append("\t".join(list(r) + ["", "", "P", "HPO:test"]))
    (d / "phenotype.hpoa").write_text("\n".join(lines) + "\n")
    return d


@pytest.fixture(scope="session")
def onto(data_dir):
    return Ontology.from_obo(data_dir / "hp.obo")


@pytest.fixture(scope="session")
def kb(data_dir, onto):
    meta, ann = read_hpoa(data_dir / "phenotype.hpoa")
    return KnowledgeBase.build(onto, ann, databases=("OMIM",), meta=meta)
