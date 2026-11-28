# Methods

## 1. Data

| Input | Source | Pinned release |
|---|---|---|
| Ontology | HPO `hp.obo` | `v2026-09-01` |
| Disease annotations | HPO `phenotype.hpoa` | `v2026-09-01` (file version 2026-09-02) |
| Independent cases | phenopacket-store `all_phenopackets.zip` | `0.1.27` |

`phenorank fetch-data` downloads these exact releases from GitHub and writes `data/manifest.json` (URL, SHA-256,
size, internal version string). `phenorank verify-data` checks local files against a manifest, and the
knowledge-base cache key includes the file checksums, so changing a file invalidates the cache.

### Preprocessing
* **Ontology.** Obsolete terms are dropped, but their ids are kept as aliases (via `replaced_by`), together with
  `alt_id`s, so older annotations and case files still resolve. The reflexive ancestor closure of `is_a` is
  computed once, in topological order, and stored in CSR arrays (`anc_indptr`, `anc_indices`). Descendants come
  from inverting the same arrays.
* **Annotations.** Only aspect `P` (phenotypic abnormality) annotations with positive qualifier and non-zero
  frequency are kept. By default only OMIM diseases are kept: the same disorder often appears in both OMIM and
  Orphanet, and keeping both would put near-duplicate competitors against every target. Frequencies are parsed
  from the HPO frequency terms (midpoint of the stated range), `n/m` and `x%`. When no frequency is given, 0.5 is
  assumed (this affects only the likelihood-ratio method). Duplicate (disease, term) rows are merged, keeping the
  max frequency and the union of references.
* **Representation.** Diseases × terms scipy sparse matrices: direct annotations (frequency), the propagated
  closure under the true-path rule, and `F_up` (the max frequency of any annotation at or below each term).

### Information content
`IC(t) = −ln p(t)`, where `p(t)` is the fraction of diseases whose propagated closure contains `t`. Terms that
annotate no disease get the IC of a single-disease term. IC is monotone non-decreasing down the ontology (a test
checks this).

## 2. Ranking methods

Let `Q` be the query terms (after removing any term that is an ancestor of another query term), `D` a disease's
direct annotations, `A(t)` the ancestors of `t`, and `U(X) = ∪ A(x)`.

| Method | Score | Uses ontology | Uses frequency / absent terms |
|---|---|---|---|
| `overlap` | `|Q ∩ D|` | no | no |
| `ic_overlap` | `Σ_{q ∈ Q∩D} IC(q)` | no | no |
| `resnik` | `mean_q max_{d∈D} IC(MICA(q,d))` | yes | no |
| `resnik_bma` | ½ (q→D + D→q best-match averages) | yes | no |
| `simgic` | `Σ IC(U(Q)∩U(D)) / Σ IC(U(Q)∪U(D))` | yes | no |
| `resnik_null` | `(resnik(Q,D) − μ_D)·√|Q| / σ_D` | yes | no |
| `lr` | `Σ_q log LR(q) + Σ_e log LR(¬e)` | yes | yes |

**Efficient Resnik.** `max_{d∈D} max_{a ∈ A(q)∩A(d)} IC(a) = max_{a ∈ A(q) ∩ U(D)} IC(a)`. So for each query term
the algorithm walks its ancestors in ascending IC order and, for each ancestor, writes its IC into the score of
every disease whose closure contains it (one CSC column slice). The last write wins and is the maximum. The cost
per query term is `O(Σ_a |diseases containing a|)`, and no pairwise term similarity is ever built. The reverse
direction (D→q) uses one `maximum.reduceat` over the ancestor CSR, which computes `max IC over A(x) ∩ U(Q)` for
every term `x` at once, followed by a sparse mat-vec. Both are checked against a brute-force pairwise MICA
implementation in the tests.

**Hub correction (`resnik_null`).** A disease with hundreds of annotations, many of them common features,
gets a high Resnik score for almost any query. μ_D and σ_D are the mean and standard deviation of disease D's
best-match IC for single random query terms. The terms are 3,000 drawn without replacement, in proportion to how
often each is used as a direct annotation, which is a fixed, data-independent null. The score is the z-statistic
of the observed query mean under that null. Computing μ, σ for all diseases takes about 0.3 s. For a one-row
override profile, the best match for *every* term is computed in a single `maximum.reduceat`. This method was
added after the first benchmark exposed hubness, and the centred vs standardised variant was picked on a
simulated dev set with a different seed and different diseases. Its phenopacket results should therefore be
treated as exploratory until replicated on new cases.

**Likelihood ratio.** For observed term `q`:
`P_D(q) = max(F_up[D,q], max_{t ∈ D, t ⊐ q} f(t)·n(q)/n(t))`. The first case is "the disease implies q". The
second is "q is a more specific form of a disease feature", where `n(·)` is the number of annotated diseases.
With noise rate η = 0.05, `P(q|D) = (1−η) P_D(q) + η P_bg(q)` and `LR = P(q|D)/P_bg(q)`, where `P_bg` is the
frequency-weighted fraction of diseases implying `q`. An excluded term `e` contributes `(1−P(e|D))/(1−P_bg(e))`.
η and the default frequency were fixed before any evaluation and never tuned.

## 3. Evaluation design

The brief's key warning is that simulating patients from the same annotations the ranker uses gives optimistic
results. The benchmark therefore reports a range of protocols, each labelled with its own:

| Condition | Query terms come from | Correct disease's profile, as the ranker sees it | Bias |
|---|---|---|---|
| A in-sample | target's annotations | full | optimistic upper bound |
| B held-out mixed | each slot hidden w.p. 0.6, else visible | 50% of annotations hidden | in between |
| C B + perturbation | B, imprecision 0.25 + 1 noise term | as B | in between |
| D held-out strict | hidden annotations only | 50% hidden | pessimistic bound |
| E phenopackets naive | published case | full | leaky (paper may be the annotation source) |
| F phenopackets LPO | published case | minus annotations supported *only* by the case's paper | primary |
| G = F restricted | as F | as F, excluding diseases left with no annotations | primary, solvable cases |

* **Overrides instead of rebuilding.** Hiding annotations changes only the target disease's row. Each ranker
  can score a replacement one-row profile (`overrides`), and a test checks that an override equal to the real
  profile gives exactly the native score. IC is not recomputed per case. The leak this allows is negligible
  (one disease out of 8,463 changes each term's counts by at most 1).
* **Perturbations.** *Imprecision* replaces a term with a random parent (never the root). *Noise* adds terms not
  implied by the target, drawn in proportion to how often each term is used as a direct annotation.
* **Ties.** All metrics are expectations under uniformly random tie-breaking (closed forms in `metrics.py`,
  checked against enumeration in the tests). Exact-match baselines produce thousands of ties, and optimistic tie
  handling would inflate them badly.
* **Uncertainty.** 95% percentile bootstrap CIs that resample *diseases*, because cases of the same disease
  (often from the same paper) are correlated. Method differences use a paired cluster bootstrap on identical
  cases.
* **No tuning on test data.** No hyperparameter was chosen by looking at any evaluation condition. The one
  post-hoc addition (`resnik_null`) is labelled as such in the report.

## 4. Robustness and error analysis

* Sweeps over query length, noise terms and imprecision (simulated), and random removal of terms from real
  cases (missing information).
* **Specific vs nonspecific.** Each real case with ≥4 terms is split into its lowest-IC half and highest-IC half,
  giving equal-size queries from the same patient.
* **Hubness.** The Gini coefficient of how often each disease takes a *wrong* top-10 slot, and the Spearman
  correlation of that count with the disease's number of annotations. This tests whether richly annotated
  diseases with many common features dominate rankings.
* **Rank vs target size.** Correlation between the target's expected rank and its number of annotations.
* **Series-aware top-10.** Also counts a hit when a sibling in the same numbered OMIM series is in the top 10.
  This separates "phenotypically indistinguishable sibling" errors from real misses.

## 5. Limitations

* Every evaluation case comes from published literature, which over-represents severe, classic and
  well-characterised presentations. Phenopacket-store and HPOA are curated by overlapping communities using
  the same term vocabulary, which favours exact-match methods compared with free-text clinical notes.
  Leave-publication-out removes direct leakage, but not shared curation style.
* The knowledge base is OMIM-only, with no gene, inheritance, age-of-onset or prevalence information. Real
  prioritisation tools (Exomiser, LIRICAL) combine phenotype with genotype.
* The text mapper is lexical (exact and fuzzy string matching), not a clinical NLP system.
* Not a medical device. The results describe ranking behaviour on curated data, not diagnostic accuracy.
