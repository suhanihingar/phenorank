"""Evaluation cases: simulated patients and independently curated phenopackets.

Simulation protocols (every simulated case is labelled with its protocol):

``in_sample``  query terms sampled from the target disease's own annotations,
               which the ranker also sees. OPTIMISTIC upper bound only.
``held_out``   a random fraction of the target disease's annotations is
               hidden from the ranker (the disease profile is overridden with
               the remaining annotations). With ``hidden_share=1`` ("strict")
               the query is sampled only from the hidden terms, so the ranker
               never sees the exact query terms for the correct disease and can
               only succeed through ontology structure: a PESSIMISTIC bound.
               With ``hidden_share<1`` ("mixed") that share of query terms is
               hidden and the rest are known features, mimicking a patient who
               shows some textbook and some unreported features.

Perturbations applied on top of either protocol:
``imprecision``  probability of replacing a term by one of its parents
                 (clinicians often record a less specific term);
``noise``        number of unrelated terms added, drawn in proportion to how
                 common they are in the annotation corpus.

None of these are clinical validation: they are derived from the same
annotation resource. Phenopacket-store cases are independently curated from
the literature, but many HPOA annotations were curated from the same papers;
``leave_publication_out`` removes those annotations from the target disease.
"""

from __future__ import annotations

import json
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .knowledge_base import KnowledgeBase


@dataclass
class Case:
    case_id: str
    target: int
    observed: list[int]
    excluded: list[int] = field(default_factory=list)
    override: dict[int, dict[int, float]] | None = None
    group: str = ""          # clustering unit for the bootstrap (disease or publication)
    protocol: str = ""
    meta: dict = field(default_factory=dict)


# ---------------------------------------------------------------------- simulation
@dataclass
class SimulationConfig:
    protocol: str = "held_out"     # held_out | in_sample
    n_terms: int = 5
    hide_fraction: float = 0.5
    imprecision: float = 0.0
    noise: int = 0
    min_annotations: int = 6
    frequency_weighted: bool = True
    hidden_share: float = 1.0      # held_out only: share of query terms drawn from hidden annotations

    def label(self) -> str:
        proto = self.protocol
        if proto == "held_out":
            proto = "held_out_strict" if self.hidden_share >= 1.0 else f"held_out_mixed({self.hidden_share:g})"
        return f"{proto}|k={self.n_terms}|imprecision={self.imprecision:g}|noise={self.noise}"


def eligible_diseases(kb: KnowledgeBase, min_annotations: int) -> np.ndarray:
    return np.flatnonzero(kb.mats.n_direct >= min_annotations)


def _sample_terms(rng, terms: list[int], freqs: np.ndarray, k: int, weighted: bool) -> list[int]:
    k = min(k, len(terms))
    p = freqs / freqs.sum() if weighted and freqs.sum() > 0 else None
    idx = rng.choice(len(terms), size=k, replace=False, p=p)
    return [terms[i] for i in idx]


def _imprecise(rng, kb: KnowledgeBase, t: int) -> int:
    parents = [p for p in kb.ontology.parents[t] if kb.phenotype_mask[p] and kb.ontology.ids[p] != "HP:0000118"]
    return int(rng.choice(parents)) if parents else t


def simulate(kb: KnowledgeBase, cfg: SimulationConfig, diseases: np.ndarray, seed: int = 0) -> list[Case]:
    rng = np.random.default_rng(seed)
    onto = kb.ontology
    # noise distribution: terms in proportion to how often they are used as direct
    # annotations (i.e. how often clinicians/curators record them)
    direct_count = np.asarray(kb.mats.direct_bin.sum(axis=0)).ravel()
    pool = np.flatnonzero(kb.phenotype_mask & (direct_count > 0))
    pool_w = direct_count[pool] / direct_count[pool].sum()
    cases = []
    for d in diseases:
        d = int(d)
        prof = kb.profiles[d]
        terms = list(prof)
        override = None
        if cfg.protocol == "in_sample":
            source = terms
        elif cfg.protocol == "held_out":
            perm = rng.permutation(len(terms))
            n_hide = max(1, int(round(cfg.hide_fraction * len(terms))))
            hidden = [terms[i] for i in perm[:n_hide]]
            visible = {terms[i]: prof[terms[i]] for i in perm[n_hide:]}
            source, override = hidden, {d: visible}
        else:
            raise ValueError(f"unknown protocol {cfg.protocol}")
        freqs = np.array([prof[t] for t in source])
        if cfg.protocol == "held_out" and cfg.hidden_share < 1.0:
            # each query slot is independently hidden with prob. hidden_share, so the
            # expected mix is the same for every query length (no rounding artefacts)
            n_hid = int(rng.binomial(cfg.n_terms, cfg.hidden_share))
            obs = _sample_terms(rng, source, freqs, n_hid, cfg.frequency_weighted) if n_hid else []
            vis_terms = list(override[d])
            if vis_terms and cfg.n_terms > n_hid:
                vf = np.array([prof[t] for t in vis_terms])
                obs += _sample_terms(rng, vis_terms, vf, cfg.n_terms - n_hid, cfg.frequency_weighted)
        else:
            obs = _sample_terms(rng, source, freqs, cfg.n_terms, cfg.frequency_weighted)
        if cfg.imprecision > 0:
            obs = [_imprecise(rng, kb, t) if rng.random() < cfg.imprecision else t for t in obs]
        if cfg.noise > 0:
            closure = set(kb.closure_terms(d).tolist())
            added = 0
            while added < cfg.noise:
                t = int(rng.choice(pool, p=pool_w))
                if t not in closure and t not in obs:
                    obs.append(t)
                    added += 1
        cases.append(Case(
            case_id=f"sim:{kb.disease_ids[d]}:{seed}", target=d, observed=list(dict.fromkeys(obs)),
            override=override, group=kb.disease_ids[d], protocol=cfg.label(),
        ))
    return cases


# ---------------------------------------------------------------------- phenopackets
_PMID_RE = re.compile(r"PMID[_:](\d+)")


def _iter_phenopacket_json(source: str | Path):
    source = Path(source)
    if source.is_file() and source.suffix == ".zip":
        with zipfile.ZipFile(source) as z:
            for name in z.namelist():
                if name.endswith(".json"):
                    yield name, json.loads(z.read(name))
    else:
        for p in sorted(source.rglob("*.json")):
            yield str(p), json.loads(p.read_text(encoding="utf-8"))


def phenopacket_version(source: str | Path) -> str:
    source = Path(source)
    if source.is_file() and source.suffix == ".zip":
        with zipfile.ZipFile(source) as z:
            tops = {n.split("/")[0] for n in z.namelist() if "/" in n}
            return ",".join(sorted(tops))
    return "directory"


def load_phenopackets(kb: KnowledgeBase, source: str | Path, leave_publication_out: bool = True,
                      min_terms: int = 1) -> tuple[list[Case], dict[str, int]]:
    """Convert phenopacket JSON (zip or directory) into evaluation cases.

    Only cases whose diagnosis is a disease in the knowledge base are kept.
    With ``leave_publication_out``, annotations of the target disease whose
    *only* supporting reference is the case's source publication are removed
    for that case, so the ranker cannot simply recall the curated paper.
    """
    stats = {"files": 0, "no_diagnosis": 0, "disease_not_in_kb": 0, "too_few_terms": 0, "kept": 0,
             "cases_with_removed_annotations": 0, "cases_with_empty_profile": 0}
    cases: list[Case] = []
    for name, pp in _iter_phenopacket_json(source):
        stats["files"] += 1
        dis = None
        for interp in pp.get("interpretations", []):
            dis = interp.get("diagnosis", {}).get("disease", {}).get("id")
            if dis:
                break
        if not dis and pp.get("diseases"):
            dis = pp["diseases"][0].get("term", {}).get("id")
        if not dis:
            stats["no_diagnosis"] += 1
            continue
        d = kb.dindex.get(dis)
        if d is None:
            stats["disease_not_in_kb"] += 1
            continue
        obs, exc = [], []
        for f in pp.get("phenotypicFeatures", []):
            tid = f.get("type", {}).get("id", "")
            t = kb.ontology.resolve(tid)
            if t is None or not kb.phenotype_mask[t]:
                continue
            (exc if f.get("excluded") else obs).append(t)
        obs = list(dict.fromkeys(obs))
        exc = [e for e in dict.fromkeys(exc) if e not in obs]
        if len(obs) < min_terms:
            stats["too_few_terms"] += 1
            continue
        pmids = set(_PMID_RE.findall(pp.get("id", "")))
        for ref in pp.get("metaData", {}).get("externalReferences", []) or []:
            pmids.update(_PMID_RE.findall(ref.get("id", "")))
        pub = sorted(pmids)[0] if pmids else ""
        override = None
        if leave_publication_out and pmids:
            refs = kb.references[d]
            pm = {f"PMID:{p}" for p in pmids}
            keep = {t: f for t, f in kb.profiles[d].items() if not refs.get(t) or not refs[t] <= pm}
            if len(keep) < len(kb.profiles[d]):
                stats["cases_with_removed_annotations"] += 1
                override = {d: keep}
                if not keep:
                    stats["cases_with_empty_profile"] += 1
        stats["kept"] += 1
        cases.append(Case(
            case_id=pp.get("id", name), target=d, observed=obs, excluded=exc, override=override,
            group=dis, protocol="phenopacket" + ("|leave_publication_out" if leave_publication_out else "|naive"),
            meta={"pmid": pub, "file": name},
        ))
    return cases, stats
