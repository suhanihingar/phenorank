"""Map free-text clinical phenotype descriptions to HPO terms.

Strategy (in order):
1. a literal HPO CURIE (``HP:0001250``) is resolved directly (alt/obsolete ids too);
2. exact match of the normalised text against term names and synonyms;
3. fuzzy match: candidate terms sharing tokens, scored by a blend of token
   Jaccard and character-level similarity.

Fuzzy matches are returned as *candidates* for a human to confirm; they are
never silently accepted as the mapping.
"""

from __future__ import annotations

import difflib
import re
from collections import defaultdict
from dataclasses import dataclass

from .ontology import PHENOTYPIC_ABNORMALITY, Ontology

_CURIE_RE = re.compile(r"^HP[:_]\d{7}$", re.I)
_NON_ALNUM = re.compile(r"[^a-z0-9]+")
_KEEP_S = ("ss", "us", "is", "sis")
SCOPE_SCORE = {"name": 1.0, "EXACT": 1.0, "RELATED": 0.9, "NARROW": 0.85, "BROAD": 0.85}


def _singular(w: str) -> str:
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 3 and w.endswith("s") and not w.endswith(_KEEP_S):
        return w[:-1]
    return w


def normalize(text: str) -> str:
    toks = _NON_ALNUM.sub(" ", text.lower()).split()
    return " ".join(_singular(t) for t in toks)


@dataclass
class Match:
    term_id: str
    term_name: str
    score: float
    matched_text: str
    method: str  # curie | exact | fuzzy


class PhenotypeMapper:
    def __init__(self, ontology: Ontology, root: str = PHENOTYPIC_ABNORMALITY):
        self.onto = ontology
        mask = ontology.subtree_mask(root)
        self._exact: dict[str, list[tuple[int, str, str]]] = defaultdict(list)
        self._tokens: dict[str, set[int]] = defaultdict(set)
        self._labels: dict[int, list[tuple[str, str]]] = defaultdict(list)
        for i in range(len(ontology)):
            if not mask[i]:
                continue
            labels = [(ontology.names[i], "name")] + [(s, scope) for s, scope in ontology.synonyms[i]]
            for text, scope in labels:
                key = normalize(text)
                if not key:
                    continue
                self._exact[key].append((i, scope, text))
                self._labels[i].append((key, text))
                for tok in key.split():
                    self._tokens[tok].add(i)
        self._mask = mask

    def map(self, text: str, n: int = 5, min_score: float = 0.5) -> list[Match]:
        text = text.strip()
        if not text:
            return []
        if _CURIE_RE.match(text):
            i = self.onto.resolve(text.upper().replace("_", ":"))
            if i is None or not self._mask[i]:
                return []
            return [Match(self.onto.ids[i], self.onto.names[i], 1.0, text, "curie")]
        key = normalize(text)
        hits = self._exact.get(key)
        if hits:
            best: dict[int, Match] = {}
            for i, scope, label in hits:
                sc = SCOPE_SCORE.get(scope, 0.8)
                if i not in best or sc > best[i].score:
                    best[i] = Match(self.onto.ids[i], self.onto.names[i], sc, label, "exact")
            return sorted(best.values(), key=lambda m: (-m.score, m.term_id))[:n]
        return self._fuzzy(key, n, min_score)

    def _fuzzy(self, key: str, n: int, min_score: float) -> list[Match]:
        qtok = set(key.split())
        cands: dict[int, int] = defaultdict(int)
        for tok in qtok:
            for i in self._tokens.get(tok, ()):
                cands[i] += 1
        if not cands:
            # fall back to prefix matches on tokens (handles minor typos / truncation)
            for tok in qtok:
                for vocab_tok, ids in self._tokens.items():
                    if len(tok) >= 4 and vocab_tok.startswith(tok[:4]):
                        for i in ids:
                            cands[i] += 1
        scored: list[Match] = []
        top = sorted(cands.items(), key=lambda kv: -kv[1])[:400]
        for i, _ in top:
            best_s, best_label = 0.0, ""
            for lkey, label in self._labels[i]:
                ltok = set(lkey.split())
                jac = len(qtok & ltok) / len(qtok | ltok)
                ratio = difflib.SequenceMatcher(None, key, lkey).ratio()
                s = 0.5 * jac + 0.5 * ratio
                if s > best_s:
                    best_s, best_label = s, label
            if best_s >= min_score:
                scored.append(Match(self.onto.ids[i], self.onto.names[i], round(best_s, 3), best_label, "fuzzy"))
        scored.sort(key=lambda m: (-m.score, m.term_id))
        return scored[:n]

    def map_many(self, texts: list[str]) -> dict[str, list[Match]]:
        return {t: self.map(t) for t in texts if t.strip()}
