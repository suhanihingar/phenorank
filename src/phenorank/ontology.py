"""Human Phenotype Ontology loading and graph operations.

The ontology is stored with integer term indices. Ancestor sets (reflexive
transitive closure of ``is_a``) are precomputed once into a CSR layout
(``anc_indptr`` / ``anc_indices``) so that downstream similarity code can
gather ancestors with numpy slicing instead of repeated graph traversal.
"""

from __future__ import annotations

import gzip
import re
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = "HP:0000001"
PHENOTYPIC_ABNORMALITY = "HP:0000118"

_SYNONYM_RE = re.compile(r'^"((?:[^"\\]|\\.)*)"\s+(EXACT|RELATED|BROAD|NARROW)')
_QUOTED_RE = re.compile(r'^"((?:[^"\\]|\\.)*)"')


@dataclass
class Term:
    id: str
    name: str = ""
    definition: str = ""
    synonyms: list[tuple[str, str]] = field(default_factory=list)
    parents: list[str] = field(default_factory=list)
    alt_ids: list[str] = field(default_factory=list)
    obsolete: bool = False
    replaced_by: str | None = None
    consider: list[str] = field(default_factory=list)


def _open_text(path: str | Path):
    path = str(path)
    if path.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, encoding="utf-8")


def parse_obo(path: str | Path) -> tuple[dict[str, str], list[Term]]:
    """Parse an OBO 1.2/1.4 file. Returns (header, terms). Only [Term] stanzas are kept."""
    header: dict[str, str] = {}
    terms: list[Term] = []
    cur: Term | None = None
    in_header, in_term = True, False
    with _open_text(path) as fh:
        for raw in fh:
            line = raw.rstrip("\n")
            if line.startswith("["):
                in_header = False
                if cur is not None:
                    terms.append(cur)
                    cur = None
                in_term = line.strip() == "[Term]"
                continue
            if not line or line.startswith("!"):
                continue
            if in_header:
                key, _, val = line.partition(":")
                header.setdefault(key.strip(), val.strip())
                continue
            if not in_term:
                continue
            key, _, val = line.partition(": ")
            if key == "id":
                cur = Term(id=val.strip())
            elif cur is None:
                continue
            elif key == "name":
                cur.name = val.strip()
            elif key == "def":
                m = _QUOTED_RE.match(val)
                cur.definition = m.group(1) if m else val
            elif key == "synonym":
                m = _SYNONYM_RE.match(val)
                if m:
                    cur.synonyms.append((m.group(1).replace('\\"', '"'), m.group(2)))
            elif key == "is_a":
                cur.parents.append(val.split()[0])
            elif key == "alt_id":
                cur.alt_ids.append(val.split()[0])
            elif key == "is_obsolete":
                cur.obsolete = val.strip() == "true"
            elif key == "replaced_by":
                cur.replaced_by = val.split()[0]
            elif key == "consider":
                cur.consider.append(val.split()[0])
    if cur is not None:
        terms.append(cur)
    return header, terms


class Ontology:
    """An is_a DAG over non-obsolete terms with precomputed ancestor closure."""

    def __init__(self, terms: list[Term], header: dict[str, str] | None = None):
        header = header or {}
        self.version = header.get("data-version", "unknown")
        live = [t for t in terms if not t.obsolete]
        self.ids: list[str] = [t.id for t in live]
        self.index: dict[str, int] = {tid: i for i, tid in enumerate(self.ids)}
        self.names: list[str] = [t.name for t in live]
        self.definitions: list[str] = [t.definition for t in live]
        self.synonyms: list[list[tuple[str, str]]] = [t.synonyms for t in live]
        self.parents: list[list[int]] = [
            [self.index[p] for p in t.parents if p in self.index] for t in live
        ]
        self.children: list[list[int]] = [[] for _ in live]
        for i, ps in enumerate(self.parents):
            for p in ps:
                self.children[p].append(i)

        # aliases: alt_ids and obsolete ids (following replaced_by chains)
        self._alias: dict[str, str] = {}
        for t in live:
            for a in t.alt_ids:
                self._alias[a] = t.id
        obsolete = {t.id: t for t in terms if t.obsolete}
        for oid, t in obsolete.items():
            target, seen = t.replaced_by, {oid}
            while target and target not in self.index and target in obsolete and target not in seen:
                seen.add(target)
                target = obsolete[target].replaced_by
            if target and target in self.index:
                self._alias[oid] = target
            elif target and target in self._alias:
                self._alias[oid] = self._alias[target]
        self._build_closure()

    # ------------------------------------------------------------------ build
    @classmethod
    def from_obo(cls, path: str | Path) -> "Ontology":
        header, terms = parse_obo(path)
        return cls(terms, header)

    def _build_closure(self) -> None:
        n = len(self.ids)
        indeg = np.array([len(p) for p in self.parents])
        order: list[int] = []
        queue = deque(int(i) for i in np.flatnonzero(indeg == 0))
        remaining = indeg.copy()
        while queue:
            i = queue.popleft()
            order.append(i)
            for c in self.children[i]:
                remaining[c] -= 1
                if remaining[c] == 0:
                    queue.append(c)
        if len(order) != n:
            raise ValueError("is_a graph contains a cycle")
        anc: list[np.ndarray] = [None] * n  # type: ignore[list-item]
        depth = np.zeros(n, dtype=np.int32)
        for i in order:
            ps = self.parents[i]
            if not ps:
                anc[i] = np.array([i], dtype=np.int32)
            else:
                anc[i] = np.unique(np.concatenate([anc[p] for p in ps] + [np.array([i], dtype=np.int32)]))
                depth[i] = 1 + max(depth[p] for p in ps)
        lens = np.fromiter((len(a) for a in anc), dtype=np.int64, count=n)
        self.anc_indptr = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
        self.anc_indices = np.concatenate(anc).astype(np.int32)
        self.depth = depth
        self.topo_order = np.array(order, dtype=np.int32)
        # descendants: invert the ancestor relation
        rows = np.repeat(np.arange(n, dtype=np.int32), lens)
        o = np.argsort(self.anc_indices, kind="stable")
        dl = np.bincount(self.anc_indices, minlength=n)
        self.desc_indptr = np.concatenate([[0], np.cumsum(dl)]).astype(np.int64)
        self.desc_indices = rows[o]

    # ------------------------------------------------------------------ access
    def __len__(self) -> int:
        return len(self.ids)

    def resolve(self, curie: str) -> int | None:
        """Map a CURIE (current, alt_id or obsolete-with-replacement) to a term index."""
        curie = curie.strip()
        if curie in self.index:
            return self.index[curie]
        target = self._alias.get(curie)
        return self.index.get(target) if target else None

    def ancestors(self, i: int) -> np.ndarray:
        """Reflexive ancestors of term ``i`` (includes ``i``)."""
        return self.anc_indices[self.anc_indptr[i]: self.anc_indptr[i + 1]]

    def descendants(self, i: int) -> np.ndarray:
        """Reflexive descendants of term ``i`` (includes ``i``)."""
        return self.desc_indices[self.desc_indptr[i]: self.desc_indptr[i + 1]]

    def is_ancestor(self, a: int, d: int) -> bool:
        """True when ``a`` is ``d`` or an ancestor of ``d``."""
        anc = self.ancestors(d)
        k = np.searchsorted(anc, a)
        return bool(k < len(anc) and anc[k] == a)

    def subtree_mask(self, root_id: str = PHENOTYPIC_ABNORMALITY) -> np.ndarray:
        mask = np.zeros(len(self), dtype=bool)
        r = self.index.get(root_id)
        if r is not None:
            mask[self.descendants(r)] = True
        return mask

    def label(self, i: int) -> str:
        return f"{self.ids[i]} {self.names[i]}"
