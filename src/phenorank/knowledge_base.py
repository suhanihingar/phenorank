"""Computational representation of phenotype-disease relationships.

A :class:`KnowledgeBase` holds, for every disease, its directly annotated HPO
terms (with frequency) and the propagated closure under the true-path rule
(a disease annotated with *Focal-onset seizure* is implicitly annotated with
*Seizure* and every other ancestor). All matrices are scipy sparse
(diseases x terms) so that each ranker scores *all* diseases with a handful of
sparse/vector operations per query term.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import sparse

from .annotations import Annotation
from .ontology import PHENOTYPIC_ABNORMALITY, Ontology


@dataclass
class DiseaseMatrices:
    """Sparse matrices for a set of disease rows (all diseases, or one override row)."""

    direct: sparse.csr_matrix        # frequency of direct annotations
    direct_bin: sparse.csr_matrix    # 1.0 where directly annotated
    direct_csc: sparse.csc_matrix
    closure: sparse.csr_matrix       # 1.0 where term is in the propagated closure
    closure_csc: sparse.csc_matrix
    fup_csc: sparse.csc_matrix       # max frequency of any annotation at-or-below the term
    n_direct: np.ndarray             # number of direct annotations per row
    closure_ic_sum: np.ndarray       # sum of IC over the closure per row

    @property
    def n_rows(self) -> int:
        return self.direct.shape[0]


def propagate_max(rows: np.ndarray, terms: np.ndarray, vals: np.ndarray, onto: Ontology,
                  n_rows: int) -> sparse.csr_matrix:
    """Propagate (row, term, value) triples to all ancestors, keeping the max value per cell."""
    n_terms = len(onto)
    if len(rows) == 0:
        return sparse.csr_matrix((n_rows, n_terms))
    ptr, idx = onto.anc_indptr, onto.anc_indices
    lens = ptr[terms + 1] - ptr[terms]
    rr = np.repeat(rows, lens)
    vv = np.repeat(vals, lens)
    starts = np.repeat(ptr[terms], lens)
    offs = np.arange(lens.sum()) - np.repeat(np.cumsum(lens) - lens, lens)
    cc = idx[starts + offs].astype(np.int64)
    key = rr.astype(np.int64) * n_terms + cc
    order = np.lexsort((-vv, key))
    ks = key[order]
    first = np.ones(len(ks), dtype=bool)
    first[1:] = ks[1:] != ks[:-1]
    sel = order[first]
    return sparse.csr_matrix((vv[sel], (rr[sel], cc[sel])), shape=(n_rows, n_terms))


@dataclass
class KnowledgeBase:
    ontology: Ontology
    disease_ids: list[str]
    disease_names: list[str]
    profiles: list[dict[int, float]]            # direct term -> frequency
    references: list[dict[int, frozenset[str]]]  # direct term -> supporting references
    meta: dict[str, str] = field(default_factory=dict)
    background_floor: float = 0.5

    def __post_init__(self) -> None:
        self.dindex = {d: i for i, d in enumerate(self.disease_ids)}
        n_d, n_t = len(self.disease_ids), len(self.ontology)
        rows, terms, vals = [], [], []
        for d, prof in enumerate(self.profiles):
            for t, f in prof.items():
                rows.append(d)
                terms.append(t)
                vals.append(f)
        rows_a = np.array(rows, dtype=np.int64)
        terms_a = np.array(terms, dtype=np.int64)
        vals_a = np.array(vals, dtype=np.float64)
        closure_f = propagate_max(rows_a, terms_a, vals_a, self.ontology, n_d)
        closure = closure_f.copy()
        closure.data[:] = 1.0
        self.term_count = np.asarray(closure.sum(axis=0)).ravel()
        # Annotation-based information content: IC(t) = -log p(t), p(t) = fraction of
        # diseases whose closure contains t. Unannotated terms get the IC of a
        # single-disease term (most specific observable value).
        p = np.maximum(self.term_count, 1.0) / n_d
        self.ic = -np.log(p)
        # Frequency-weighted background probability that a random disease implies t.
        self.p_background = np.maximum(
            np.asarray(closure_f.sum(axis=0)).ravel() / n_d, self.background_floor / n_d
        )
        self.phenotype_mask = self.ontology.subtree_mask(PHENOTYPIC_ABNORMALITY)
        self.mats = self._make_mats(rows_a, terms_a, vals_a, n_d, closure_f)

    # ------------------------------------------------------------------ construction
    @classmethod
    def build(cls, ontology: Ontology, annotations: list[Annotation],
              databases: tuple[str, ...] | None = ("OMIM",), meta: dict[str, str] | None = None,
              ) -> "KnowledgeBase":
        """Build from parsed HPOA rows.

        Keeps aspect ``P`` (phenotypic abnormality), positive, non-zero-frequency
        annotations whose term resolves to a current term below HP:0000118.
        Duplicate (disease, term) rows are merged: max frequency, union of references.
        """
        pa_mask = ontology.subtree_mask(PHENOTYPIC_ABNORMALITY)
        agg: dict[str, dict[int, float]] = {}
        refs: dict[str, dict[int, set[str]]] = {}
        names: dict[str, str] = {}
        dropped = {"negated": 0, "zero_frequency": 0, "unresolved": 0, "not_phenotype": 0, "database": 0}
        for a in annotations:
            if a.aspect and a.aspect != "P":
                continue
            if databases and a.disease_id.split(":")[0] not in databases:
                dropped["database"] += 1
                continue
            if a.negated:
                dropped["negated"] += 1
                continue
            if a.frequency <= 0:
                dropped["zero_frequency"] += 1
                continue
            t = ontology.resolve(a.hpo_id)
            if t is None:
                dropped["unresolved"] += 1
                continue
            if not pa_mask[t]:
                dropped["not_phenotype"] += 1
                continue
            prof = agg.setdefault(a.disease_id, {})
            prof[t] = max(prof.get(t, 0.0), a.frequency)
            refs.setdefault(a.disease_id, {}).setdefault(t, set()).update(a.references)
            names.setdefault(a.disease_id, a.disease_name)
        ids = sorted(agg)
        m = dict(meta or {})
        m.update({f"dropped_{k}": str(v) for k, v in dropped.items()})
        m["databases"] = ",".join(databases) if databases else "all"
        return cls(
            ontology=ontology,
            disease_ids=ids,
            disease_names=[names[d] for d in ids],
            profiles=[agg[d] for d in ids],
            references=[{t: frozenset(r) for t, r in refs[d].items()} for d in ids],
            meta=m,
        )

    def _make_mats(self, rows, terms, vals, n_rows, closure_f=None) -> DiseaseMatrices:
        n_t = len(self.ontology)
        if closure_f is None:
            closure_f = propagate_max(rows, terms, vals, self.ontology, n_rows)
        direct = sparse.csr_matrix((vals, (rows, terms)), shape=(n_rows, n_t))
        direct.sum_duplicates()
        direct_bin = direct.copy()
        direct_bin.data[:] = 1.0
        closure = closure_f.copy()
        closure.data[:] = 1.0
        return DiseaseMatrices(
            direct=direct,
            direct_bin=direct_bin,
            direct_csc=direct.tocsc(),
            closure=closure,
            closure_csc=closure.tocsc(),
            fup_csc=closure_f.tocsc(),
            n_direct=np.diff(direct.indptr).astype(np.float64),
            closure_ic_sum=closure @ self.ic,
        )

    def profile_matrices(self, profile: dict[int, float]) -> DiseaseMatrices:
        """Matrices for a single hypothetical disease row (used for held-out overrides)."""
        terms = np.fromiter(profile.keys(), dtype=np.int64, count=len(profile))
        vals = np.fromiter(profile.values(), dtype=np.float64, count=len(profile))
        rows = np.zeros(len(terms), dtype=np.int64)
        return self._make_mats(rows, terms, vals, 1)

    # ------------------------------------------------------------------ helpers
    @property
    def n_diseases(self) -> int:
        return len(self.disease_ids)

    def closure_terms(self, d: int) -> np.ndarray:
        c = self.mats.closure
        return c.indices[c.indptr[d]: c.indptr[d + 1]]

    def summary(self) -> dict[str, object]:
        n_ann = int(self.mats.direct.nnz)
        return {
            "hpo_version": self.ontology.version,
            "annotation_version": self.meta.get("version", "unknown"),
            "databases": self.meta.get("databases"),
            "n_terms": len(self.ontology),
            "n_diseases": self.n_diseases,
            "n_annotations": n_ann,
            "median_terms_per_disease": float(np.median(self.mats.n_direct)) if self.n_diseases else 0.0,
        }
