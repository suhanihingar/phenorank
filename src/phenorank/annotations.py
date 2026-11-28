"""Parsing of the HPO disease annotation file (``phenotype.hpoa``)."""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path

# HPO frequency subontology terms -> point estimate (midpoint of the stated range)
FREQUENCY_TERMS = {
    "HP:0040280": 1.0,    # Obligate (100%)
    "HP:0040281": 0.895,  # Very frequent (80-99%)
    "HP:0040282": 0.545,  # Frequent (30-79%)
    "HP:0040283": 0.17,   # Occasional (5-29%)
    "HP:0040284": 0.025,  # Very rare (1-4%)
    "HP:0040285": 0.0,    # Excluded (0%)
}
_RATIO_RE = re.compile(r"^(\d+)\s*/\s*(\d+)$")
_PCT_RE = re.compile(r"^(\d+(?:\.\d+)?)\s*%$")


def parse_frequency(raw: str, default: float) -> float:
    """Convert an HPOA frequency field (HPO term, ``n/m`` or ``x%``) to a probability."""
    s = (raw or "").strip()
    if not s:
        return default
    if s in FREQUENCY_TERMS:
        return FREQUENCY_TERMS[s]
    m = _RATIO_RE.match(s)
    if m:
        n, d = int(m.group(1)), int(m.group(2))
        return n / d if d > 0 else default
    m = _PCT_RE.match(s)
    if m:
        return min(float(m.group(1)) / 100.0, 1.0)
    return default


@dataclass(frozen=True)
class Annotation:
    disease_id: str
    disease_name: str
    hpo_id: str
    frequency: float
    references: tuple[str, ...]
    evidence: str
    negated: bool
    aspect: str


def read_hpoa(path: str | Path, default_frequency: float = 0.5) -> tuple[dict[str, str], list[Annotation]]:
    """Read ``phenotype.hpoa``. Returns (metadata from ``#key: value`` lines, annotations)."""
    meta: dict[str, str] = {}
    rows: list[Annotation] = []
    with open(path, encoding="utf-8") as fh:
        lines = []
        for line in fh:
            if line.startswith("#"):
                k, _, v = line[1:].partition(":")
                meta[k.strip()] = v.strip()
            else:
                lines.append(line)
    reader = csv.DictReader(lines, delimiter="\t")
    for r in reader:
        refs = tuple(x.strip() for x in (r.get("reference") or "").split(";") if x.strip())
        rows.append(
            Annotation(
                disease_id=r["database_id"].strip(),
                disease_name=(r.get("disease_name") or "").strip(),
                hpo_id=r["hpo_id"].strip(),
                frequency=parse_frequency(r.get("frequency", ""), default_frequency),
                references=refs,
                evidence=(r.get("evidence") or "").strip(),
                negated=(r.get("qualifier") or "").strip().upper() == "NOT",
                aspect=(r.get("aspect") or "").strip(),
            )
        )
    return meta, rows
