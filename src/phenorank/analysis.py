"""Robustness and error analysis helpers."""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .cases import Case
from .knowledge_base import KnowledgeBase


def gini(x: np.ndarray) -> float:
    x = np.sort(np.asarray(x, dtype=float))
    if x.sum() == 0:
        return 0.0
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1) @ x / (n * x.sum()))


def hubness(tops: np.ndarray, cases: list[Case], kb: KnowledgeBase, k: int = 10, n_hubs: int = 10) -> dict:
    """How concentrated are *wrong* top-k slots on a few diseases?

    Counts, for every disease, how often it appears in the top-k for cases of
    other diseases. A few diseases with many generic annotations dominating
    these slots is the "common phenotypes dominate rankings" failure mode.
    """
    n_d = kb.n_diseases
    counts = np.zeros(n_d)
    for row, c in zip(tops[:, :k], cases):
        wrong = row[row != c.target]
        np.add.at(counts, wrong, 1)
    n_ann = kb.mats.n_direct
    rho, p = spearmanr(counts, n_ann)
    order = np.argsort(-counts)[:n_hubs]
    total_slots = counts.sum()
    return {
        "gini": gini(counts),
        "share_top1pct": float(np.sort(counts)[::-1][: max(1, n_d // 100)].sum() / max(total_slots, 1)),
        "spearman_appearances_vs_n_annotations": float(rho),
        "spearman_p": float(p),
        "hubs": [
            {"disease_id": kb.disease_ids[d], "disease_name": kb.disease_names[d],
             "appearances": int(counts[d]), "pct_of_cases": float(100 * counts[d] / len(cases)),
             "n_annotations": int(n_ann[d])}
            for d in order
        ],
    }


def rank_vs_annotation_count(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (cond, m), sub in df.groupby(["condition", "method"], sort=False):
        rho, p = spearmanr(sub["target_n_annotations"], sub["rank"])
        rho_ic, p_ic = spearmanr(sub["mean_query_ic"], sub["rr"])
        rows.append({"condition": cond, "method": m, "spearman_rank_vs_target_size": rho, "p": p,
                     "spearman_rr_vs_query_ic": rho_ic, "p_ic": p_ic})
    return pd.DataFrame(rows)


def specificity_split(cases: list[Case], kb: KnowledgeBase, min_terms: int = 4) -> tuple[list[Case], list[Case]]:
    """For each case with >= min_terms observed terms, make two equal-size queries:
    the least informative half (lowest IC) and the most informative half."""
    low, high = [], []
    for c in cases:
        if len(c.observed) < min_terms:
            continue
        obs = sorted(c.observed, key=lambda t: kb.ic[t])
        h = len(obs) // 2
        for lst, terms, tag in ((low, obs[:h], "nonspecific"), (high, obs[-h:], "specific")):
            cc = copy.copy(c)
            cc.observed, cc.excluded = list(terms), []
            cc.case_id = f"{c.case_id}"
            cc.protocol = f"{c.protocol}|{tag}_half"
            lst.append(cc)
    return low, high


def subsample_terms(cases: list[Case], keep_fraction: float, seed: int = 0) -> list[Case]:
    """Simulate missing clinical information: keep a random fraction of observed terms (>= 1)."""
    rng = np.random.default_rng(seed)
    out = []
    for c in cases:
        n = max(1, int(round(keep_fraction * len(c.observed))))
        cc = copy.copy(c)
        cc.observed = [c.observed[i] for i in sorted(rng.choice(len(c.observed), n, replace=False))]
        cc.excluded = []
        cc.protocol = f"{c.protocol}|keep={keep_fraction:g}"
        out.append(cc)
    return out


def worst_failures(df: pd.DataFrame, kb: KnowledgeBase, method: str, n: int = 10) -> pd.DataFrame:
    sub = df[df["method"] == method].sort_values("rank", ascending=False).head(n)
    names = dict(zip(kb.disease_ids, kb.disease_names))
    return pd.DataFrame({
        "case_id": sub["case_id"], "target": sub["target"].map(names), "rank": sub["rank"].round(1),
        "n_terms": sub["n_terms"], "mean_query_ic": sub["mean_query_ic"].round(2),
        "predicted": sub["top1_pred"].map(names),
    })


def annotation_selection_bias(kb: KnowledgeBase, cases: list[Case]) -> dict:
    """How richly annotated are the diseases of evaluation cases compared with the whole knowledge base?"""
    n = kb.mats.n_direct
    per_case = np.array([n[c.target] for c in cases])
    per_disease = np.array([n[d] for d in {c.target for c in cases}])
    return {"kb_median": float(np.median(n)), "case_median": float(np.median(per_case)),
            "disease_median": float(np.median(per_disease)),
            "mean_percentile": float(100 * np.mean([(n < x).mean() for x in per_case]))}
