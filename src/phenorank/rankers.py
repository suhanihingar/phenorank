"""Phenotype-driven disease ranking methods.

Every ranker scores *all* diseases for a :class:`Query` and returns a vector
aligned with ``kb.disease_ids``. Rankers can also score a hypothetical
replacement profile for selected diseases (``overrides``), which is how the
held-out and leave-publication-out evaluations hide annotations from the
target disease without rebuilding the knowledge base.

Implemented methods
-------------------
overlap      exact-term overlap count (no ontology)
ic_overlap   exact-term overlap weighted by information content (no ontology)
resnik       mean over query terms of the best Resnik similarity to the disease
             (query -> disease, Phenomizer-style)
resnik_bma   symmetric best-match average of Resnik similarity
simgic       IC-weighted Jaccard of the two ancestor closures (simGIC)
lr           likelihood-ratio model with a noise term; uses annotation
             frequencies and excluded (absent) phenotypes
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .knowledge_base import DiseaseMatrices, KnowledgeBase


@dataclass
class Query:
    observed: list[int]
    excluded: list[int] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def prepare_query(kb: KnowledgeBase, observed: list[str | int], excluded: list[str | int] = (),
                  remove_redundant: bool = True) -> Query:
    """Resolve CURIEs, drop non-phenotype terms and (optionally) redundant ancestors.

    If a query contains both *Seizure* and its child *Focal-onset seizure*, the
    ancestor carries no extra information but would be double counted by most
    measures, so it is removed by default.
    """
    onto = kb.ontology
    warnings: list[str] = []

    def _resolve(items):
        out = []
        for x in items:
            i = x if isinstance(x, (int, np.integer)) else onto.resolve(str(x))
            if i is None:
                warnings.append(f"unknown term {x}")
            elif not kb.phenotype_mask[i]:
                warnings.append(f"{onto.ids[i]} is not under Phenotypic abnormality; ignored")
            else:
                out.append(int(i))
        return list(dict.fromkeys(out))

    obs = _resolve(observed)
    exc = [e for e in _resolve(excluded) if e not in obs]
    if remove_redundant and len(obs) > 1:
        keep = []
        for q in obs:
            if not any(o != q and onto.is_ancestor(q, o) for o in obs):
                keep.append(q)
        if len(keep) < len(obs):
            warnings.append(f"removed {len(obs) - len(keep)} redundant ancestor term(s)")
        obs = keep
    return Query(observed=obs, excluded=exc, warnings=warnings)


class Ranker:
    name = "base"
    description = ""
    uses_ontology = True
    uses_excluded = False

    def __init__(self, kb: KnowledgeBase):
        self.kb = kb
        self.onto = kb.ontology
        self.ic = kb.ic
        # ancestors of each term sorted by ascending IC (used by best-match loops)
        self._anc_sorted: dict[int, np.ndarray] = {}

    def _ancestors_by_ic(self, t: int) -> np.ndarray:
        a = self._anc_sorted.get(t)
        if a is None:
            anc = self.onto.ancestors(t)
            a = anc[np.argsort(self.ic[anc], kind="stable")]
            self._anc_sorted[t] = a
        return a

    def _score(self, q: Query, m: DiseaseMatrices) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    def score(self, q: Query, overrides: dict[int, "dict[int, float] | DiseaseMatrices | None"] | None = None,
              ) -> np.ndarray:
        """Score all diseases. ``overrides`` maps a disease index to a replacement
        profile (dict term->frequency, prebuilt one-row matrices, or empty/None
        for a disease with no remaining annotations)."""
        if not q.observed and not (self.uses_excluded and q.excluded):
            return np.zeros(self.kb.n_diseases)
        s = self._score(q, self.kb.mats).astype(np.float64, copy=True)
        for d, prof in (overrides or {}).items():
            if prof is None or (isinstance(prof, dict) and not prof):
                s[d] = self._empty_score(q)
            else:
                m = prof if isinstance(prof, DiseaseMatrices) else self.kb.profile_matrices(prof)
                s[d] = self._score(q, m)[0]
        return s

    def _empty_score(self, q: Query) -> float:
        """Score of a disease with no annotations at all."""
        return 0.0

    def rank(self, q: Query, top: int = 10) -> list[dict]:
        s = self.score(q)
        order = np.argsort(-s, kind="stable")[:top]
        return [
            {"rank": r + 1, "disease_id": self.kb.disease_ids[d], "disease_name": self.kb.disease_names[d],
             "score": float(s[d])}
            for r, d in enumerate(order)
        ]

    def explain(self, q: Query, d: int) -> list[dict]:
        """Per-query-term contribution for disease ``d`` (default: exact matches)."""
        prof = self.kb.profiles[d]
        return [
            {"query_term": self.onto.label(t), "matched": self.onto.label(t) if t in prof else "-",
             "contribution": float(self.ic[t]) if t in prof else 0.0}
            for t in q.observed
        ]


# ---------------------------------------------------------------------- baselines
class OverlapRanker(Ranker):
    name = "overlap"
    description = "Exact-term overlap count (no ontology)"
    uses_ontology = False

    def _weights(self, q: Query) -> np.ndarray:
        w = np.zeros(len(self.onto))
        w[q.observed] = 1.0
        return w

    def _score(self, q, m):
        return m.direct_bin @ self._weights(q)


class ICOverlapRanker(OverlapRanker):
    name = "ic_overlap"
    description = "Exact-term overlap weighted by information content (no ontology)"

    def _weights(self, q):
        w = np.zeros(len(self.onto))
        w[q.observed] = self.ic[q.observed]
        return w


# ---------------------------------------------------------------------- ontology-aware
class ResnikRanker(Ranker):
    """Resnik similarity: sim(q, d) = IC of the most informative common ancestor.

    Because max over disease terms of max over common ancestors equals the max
    IC over ``ancestors(q) ∩ closure(D)``, the query->disease best match for all
    diseases is computed by walking the ancestors of q in ascending IC order and
    overwriting the scores of the diseases whose closure contains each ancestor.
    """

    name = "resnik"
    description = "Resnik best-match average, query -> disease (Phenomizer-style)"

    def _q_to_d(self, q: Query, m: DiseaseMatrices) -> np.ndarray:
        n = m.n_rows
        total = np.zeros(n)
        cp, ci = m.closure_csc.indptr, m.closure_csc.indices
        best = np.empty(n)
        for t in q.observed:
            best[:] = 0.0
            for a in self._ancestors_by_ic(t):
                lo, hi = cp[a], cp[a + 1]
                if hi > lo:
                    best[ci[lo:hi]] = self.ic[a]
            total += best
        return total / max(len(q.observed), 1)

    def _score(self, q, m):
        return self._q_to_d(q, m)

    def _mica(self, t: int, d: int) -> tuple[int | None, int | None]:
        closure = set(self.kb.closure_terms(d).tolist())
        for a in self._ancestors_by_ic(t)[::-1]:
            if a in closure:
                # disease term through which the ancestor is reached (most specific)
                cands = [x for x in self.kb.profiles[d] if self.onto.is_ancestor(a, x)]
                return int(a), max(cands, key=lambda x: self.ic[x]) if cands else None
        return None, None

    def explain(self, q, d):
        out = []
        for t in q.observed:
            a, via = self._mica(t, d)
            out.append({
                "query_term": self.onto.label(t),
                "common_ancestor": self.onto.label(a) if a is not None else "-",
                "via_disease_term": self.onto.label(via) if via is not None else "-",
                "contribution": float(self.ic[a]) if a is not None else 0.0,
            })
        return out


class ResnikBMARanker(ResnikRanker):
    name = "resnik_bma"
    description = "Resnik symmetric best-match average (penalises unmatched disease features)"

    def _d_to_q(self, q: Query, m: DiseaseMatrices) -> np.ndarray:
        onto = self.onto
        v = np.zeros(len(onto))
        u = np.unique(np.concatenate([onto.ancestors(t) for t in q.observed]))
        v[u] = self.ic[u]
        # w[x] = max IC over ancestors(x) ∩ closure(Q), for every term x at once
        w = np.maximum.reduceat(v[onto.anc_indices], onto.anc_indptr[:-1])
        return (m.direct_bin @ w) / np.maximum(m.n_direct, 1.0)

    def _score(self, q, m):
        return 0.5 * (self._q_to_d(q, m) + self._d_to_q(q, m))


class ResnikNullRanker(ResnikRanker):
    """Resnik (query -> disease) corrected for each disease's *baseline* similarity.

    Richly annotated diseases with many common features match almost any query
    moderately well, so they crowd the top of the ranking ("hubs"). For every
    disease we estimate the expected best-match IC for a random query term
    (terms drawn in proportion to how often they are used as annotations) and
    subtract it; ``standardize=True`` also divides by the null standard
    deviation of a k-term mean (a z-score, as in Phenomizer-style p-values).
    No parameter is fitted to evaluation data.

    Added after the first benchmark revealed hubness (see BENCHMARK.md); the
    centred vs standardised variant was chosen on simulated data only.
    """

    name = "resnik_null"
    description = "Resnik q->d standardised against each disease's score for random terms (hub correction)"

    def __init__(self, kb, n_null: int = 3000, seed: int = 0, standardize: bool = True):
        super().__init__(kb)
        self.standardize = standardize
        direct_count = np.asarray(kb.mats.direct_bin.sum(axis=0)).ravel()
        pool = np.flatnonzero(kb.phenotype_mask & (direct_count > 0))
        rng = np.random.default_rng(seed)
        n = min(n_null, len(pool))
        self.null_terms = rng.choice(pool, size=n, replace=False, p=direct_count[pool] / direct_count[pool].sum())
        m = kb.mats
        cp, ci = m.closure_csc.indptr, m.closure_csc.indices
        s1 = np.zeros(kb.n_diseases)
        s2 = np.zeros(kb.n_diseases)
        best = np.empty(kb.n_diseases)
        for t in self.null_terms:
            best[:] = 0.0
            for a in self._ancestors_by_ic(t):
                lo, hi = cp[a], cp[a + 1]
                if hi > lo:
                    best[ci[lo:hi]] = self.ic[a]
            s1 += best
            s2 += best * best
        self.mu = s1 / n
        self.sd = np.sqrt(np.maximum(s2 / n - self.mu ** 2, 1e-12))

    def _null_for(self, m: DiseaseMatrices) -> tuple[np.ndarray, np.ndarray]:
        if m is self.kb.mats:
            return self.mu, self.sd
        # one-row profile: best-match IC for *every* term at once via reduceat
        onto = self.onto
        v = np.zeros(len(onto))
        cols = m.closure.indices
        v[cols] = self.ic[cols]
        w = np.maximum.reduceat(v[onto.anc_indices], onto.anc_indptr[:-1])[self.null_terms]
        return np.array([w.mean()]), np.array([max(w.std(), 1e-6)])

    def _score(self, q, m):
        raw = self._q_to_d(q, m)
        mu, sd = self._null_for(m)
        if self.standardize:
            return (raw - mu) * np.sqrt(len(q.observed)) / np.maximum(sd, 1e-6)
        return raw - mu

    def _empty_score(self, q):
        return 0.0


class SimGICRanker(Ranker):
    name = "simgic"
    description = "simGIC: IC-weighted Jaccard of ancestor closures"

    def _score(self, q, m):
        u = np.unique(np.concatenate([self.onto.ancestors(t) for t in q.observed]))
        vq = np.zeros(len(self.onto))
        vq[u] = self.ic[u]
        inter = m.closure @ vq
        union = m.closure_ic_sum + vq.sum() - inter
        return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)

    def explain(self, q, d):
        closure = set(self.kb.closure_terms(d).tolist())
        out = []
        for t in q.observed:
            shared = [a for a in self.onto.ancestors(t) if a in closure]
            best = max(shared, key=lambda a: self.ic[a]) if shared else None
            out.append({"query_term": self.onto.label(t),
                        "most_specific_shared": self.onto.label(best) if best is not None else "-",
                        "contribution": float(self.ic[best]) if best is not None else 0.0})
        return out


class LikelihoodRatioRanker(Ranker):
    """Naive-Bayes likelihood-ratio ranking with an explicit noise model.

    For an observed term q and disease D:

    * ``P_D(q)`` = max annotation frequency of any disease term at or below q
      (D implies q), or, if q is *more specific* than a disease term t,
      ``f(t) * n(q)/n(t)`` (the chance that t presents as the specific q);
    * the patient term arises from the disease with prob. ``1 - eta`` and is
      unrelated noise with prob. ``eta``:  P(q | D) = (1-eta) P_D(q) + eta P_bg(q)
    * LR(q) = P(q | D) / P_bg(q), where P_bg is the frequency-weighted fraction
      of diseases implying q.

    Excluded terms contribute (1 - P(e | D)) / (1 - P_bg(e)). The score is the
    sum of log LRs (uniform prior over diseases). Hyperparameters are fixed a
    priori, not tuned on any evaluation set.
    """

    name = "lr"
    description = "Likelihood-ratio model (frequencies, noise term, excluded phenotypes)"
    uses_excluded = True

    def __init__(self, kb, eta: float = 0.05):
        super().__init__(kb)
        self.eta = eta
        self.count = np.maximum(kb.term_count, 0.5)

    def _p_disease(self, t: int, m: DiseaseMatrices) -> np.ndarray:
        n = m.n_rows
        p = np.zeros(n)
        fp, fi, fd = m.fup_csc.indptr, m.fup_csc.indices, m.fup_csc.data
        p[fi[fp[t]:fp[t + 1]]] = fd[fp[t]:fp[t + 1]]
        dp, di, dd = m.direct_csc.indptr, m.direct_csc.indices, m.direct_csc.data
        for a in self.onto.ancestors(t):
            if a == t or dp[a + 1] == dp[a]:
                continue
            rows = di[dp[a]:dp[a + 1]]
            cand = dd[dp[a]:dp[a + 1]] * min(self.count[t] / self.count[a], 1.0)
            p[rows] = np.maximum(p[rows], cand)
        return p

    def _term_llr(self, t: int, m: DiseaseMatrices, excluded: bool) -> np.ndarray:
        bg = self.kb.p_background[t]
        if excluded:
            fp, fi, fd = m.fup_csc.indptr, m.fup_csc.indices, m.fup_csc.data
            pd = np.zeros(m.n_rows)
            pd[fi[fp[t]:fp[t + 1]]] = fd[fp[t]:fp[t + 1]]
            p = (1 - self.eta) * pd + self.eta * bg
            return np.log(np.maximum(1 - p, 1e-6) / max(1 - bg, 1e-6))
        p = (1 - self.eta) * self._p_disease(t, m) + self.eta * bg
        return np.log(p / bg)

    def _score(self, q, m):
        s = np.zeros(m.n_rows)
        for t in q.observed:
            s += self._term_llr(t, m, excluded=False)
        for t in q.excluded:
            s += self._term_llr(t, m, excluded=True)
        return s

    def _empty_score(self, q):
        return len(q.observed) * float(np.log(self.eta)) + sum(
            float(np.log(max(1 - self.eta * self.kb.p_background[t], 1e-6) / max(1 - self.kb.p_background[t], 1e-6)))
            for t in q.excluded)

    def explain(self, q, d):
        m = self.kb.mats
        rows = []
        for t in q.observed:
            llr = self._term_llr(t, m, excluded=False)[d]
            rows.append({"query_term": self.onto.label(t), "type": "observed", "contribution": float(llr)})
        for t in q.excluded:
            llr = self._term_llr(t, m, excluded=True)[d]
            rows.append({"query_term": self.onto.label(t), "type": "excluded", "contribution": float(llr)})
        return rows


RANKERS: dict[str, type[Ranker]] = {
    cls.name: cls
    for cls in (OverlapRanker, ICOverlapRanker, ResnikRanker, ResnikBMARanker, ResnikNullRanker, SimGICRanker,
                LikelihoodRatioRanker)
}


def build_rankers(kb: KnowledgeBase, names: list[str] | None = None) -> dict[str, Ranker]:
    names = names or list(RANKERS)
    unknown = set(names) - set(RANKERS)
    if unknown:
        raise ValueError(f"unknown ranker(s): {sorted(unknown)}; choose from {sorted(RANKERS)}")
    return {n: RANKERS[n](kb) for n in names}
