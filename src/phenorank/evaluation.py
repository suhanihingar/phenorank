"""Run rankers over evaluation cases and summarise performance."""

from __future__ import annotations

import re
import time

import numpy as np
import pandas as pd

from .cases import Case
from .knowledge_base import KnowledgeBase
from .metrics import KS, bootstrap_mean_ci, paired_bootstrap_diff, per_case_metrics, rank_counts
from .rankers import Query, Ranker

_SERIES_RE = re.compile(r"[,;]?\s*(type\s+)?\d+[a-z]?\s*$", re.I)


def series_stem(name: str) -> str:
    """'Developmental and epileptic encephalopathy 96' -> 'developmental and epileptic encephalopathy'."""
    return _SERIES_RE.sub("", name.lower()).strip()


def evaluate(rankers: dict[str, Ranker], cases: list[Case], kb: KnowledgeBase, top_n: int = 10,
             condition: str = "") -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Return a long per-(case, method) table and the top-N disease indices per method."""
    stems = [series_stem(n) for n in kb.disease_names]
    recs: list[dict] = []
    tops = {m: np.zeros((len(cases), top_n), dtype=np.int32) for m in rankers}
    timing = {m: 0.0 for m in rankers}
    for ci, c in enumerate(cases):
        ov = None
        if c.override:
            ov = {d: (kb.profile_matrices(p) if p else None) for d, p in c.override.items()}
        target_prof = (c.override or {}).get(c.target, kb.profiles[c.target])
        target_closure = (set(kb.mats.closure.indices[kb.mats.closure.indptr[c.target]:
                                                     kb.mats.closure.indptr[c.target + 1]].tolist())
                          if c.target not in (c.override or {}) else
                          {a for t in (target_prof or {}) for a in kb.ontology.ancestors(t).tolist()})
        exact_cov = float(np.mean([t in (target_prof or {}) for t in c.observed])) if c.observed else 0.0
        implied_cov = float(np.mean([t in target_closure for t in c.observed])) if c.observed else 0.0
        q_full = Query(observed=c.observed, excluded=c.excluded)
        q_obs = Query(observed=c.observed)
        qic = kb.ic[c.observed] if c.observed else np.array([0.0])
        for name, r in rankers.items():
            t0 = time.perf_counter()
            s = r.score(q_full if r.uses_excluded else q_obs, overrides=ov)
            timing[name] += time.perf_counter() - t0
            g, e = rank_counts(s, c.target)
            top = np.argsort(-s, kind="stable")[:top_n]
            tops[name][ci] = top
            rec = {
                "condition": condition or c.protocol, "case_id": c.case_id, "method": name,
                "target": kb.disease_ids[c.target], "group": c.group, "n_terms": len(c.observed),
                "n_excluded": len(c.excluded), "mean_query_ic": float(qic.mean()),
                "max_query_ic": float(qic.max()), "target_n_annotations": len(target_prof or {}),
                "exact_coverage": exact_cov, "implied_coverage": implied_cov,
                "greater": g, "ties": e, "top1_pred": kb.disease_ids[int(top[0])],
                "series_hit10": bool(any(stems[int(x)] == stems[c.target] for x in top)),
            }
            rec.update({k: float(v) for k, v in per_case_metrics(g, e).items()})
            recs.append(rec)
    df = pd.DataFrame.from_records(recs)
    df.attrs["seconds_per_query"] = {m: t / max(len(cases), 1) for m, t in timing.items()}
    return df, tops


def summarize(df: pd.DataFrame, metrics=("top1", "top5", "top10", "rr"), n_boot: int = 2000,
              cluster: bool = True, seed: int = 0) -> pd.DataFrame:
    """Mean and 95% (cluster) bootstrap CI per condition x method."""
    rows = []
    for (cond, method), sub in df.groupby(["condition", "method"], sort=False):
        row = {"condition": cond, "method": method, "n_cases": len(sub),
               "n_clusters": sub["group"].nunique()}
        groups = sub["group"].to_numpy() if cluster else None
        for m in metrics:
            mean, lo, hi = bootstrap_mean_ci(sub[m].to_numpy(), groups, n_boot=n_boot, seed=seed)
            row[m], row[f"{m}_lo"], row[f"{m}_hi"] = mean, lo, hi
        row["median_rank"] = float(sub["rank"].median())
        row["exact_coverage"] = float(sub["exact_coverage"].mean())
        row["implied_coverage"] = float(sub["implied_coverage"].mean())
        row["mean_ties"] = float(sub["ties"].mean())
        row["series_hit10"] = float(sub["series_hit10"].mean())
        rows.append(row)
    return pd.DataFrame(rows)


def compare_methods(df: pd.DataFrame, reference: str, metric: str = "rr", n_boot: int = 2000,
                    seed: int = 0) -> pd.DataFrame:
    """Paired cluster-bootstrap difference of each method vs ``reference`` per condition."""
    rows = []
    for cond, sub in df.groupby("condition", sort=False):
        wide = sub.pivot_table(index=["case_id", "group"], columns="method", values=metric).reset_index()
        if reference not in wide:
            continue
        for m in [c for c in wide.columns if c not in ("case_id", "group", reference)]:
            res = paired_bootstrap_diff(wide[m].to_numpy(), wide[reference].to_numpy(),
                                        wide["group"].to_numpy(), n_boot=n_boot, seed=seed)
            rows.append({"condition": cond, "method": m, "reference": reference, "metric": metric, **res})
    return pd.DataFrame(rows)


__all__ = ["evaluate", "summarize", "compare_methods", "series_stem", "KS"]
