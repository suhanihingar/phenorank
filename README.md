# phenorank

**Phenotype-driven rare disease prioritisation using ontology-based similarity, with a leakage-aware evaluation.**

Given a patient's clinical features, phenorank maps them to Human Phenotype Ontology (HPO) terms. It then scores
all 8,463 OMIM diseases using one of seven ranking methods and returns a ranked candidate list with a per-feature
explanation. The interface is not the main contribution. The main contribution is the ranking methods and, above
all, **how they are evaluated**: optimistic simulations, pessimistic simulations and 10,345 independently curated
published cases, with source-publication leakage removed and uncertainty quantified by cluster bootstrap.

> Research prototype. Not a diagnostic device. The numbers below describe ranking behaviour on curated data, not
![phenorank demo app](results/figures/Screenshot 2026-11-28 at 1.11.20 PM.png)
> diagnostic accuracy in a clinic.

![phenorank demo app](results/figures/app_screenshot.png)

```text
$ phenorank rank "Developmental delay" "Intellectual disability" "Feeding difficulties" \
                 "Hypotonia" "Seizures" "Speech delay" --method resnik_bma --explain
  'Seizures' -> HP:0001250 Seizure
  ...
rank     score  disease
   1     1.526  OMIM:617601  Intellectual developmental disorder, autosomal dominant 46
   2     1.493  OMIM:618103  Intellectual developmental disorder, autosomal recessive 64
why Intellectual developmental disorder, autosomal dominant 46?
  query_term=HP:0011968 Feeding difficulties | common_ancestor=HP:0011968 | via_disease_term=HP:0033454 Tube feeding | contribution=2.25
```

## Key findings

Full tables, CIs and figures: [`results/BENCHMARK.md`](results/BENCHMARK.md). Design: [`docs/METHODS.md`](docs/METHODS.md).

![Top-10 accuracy by protocol](results/figures/main_top10.png)

1. **Annotation-derived simulation is badly optimistic, as the brief warned.** When query terms are sampled
   from the annotations the ranker uses, IC-weighted overlap reaches 99.7% top-10. On published cases with each
   case's own paper removed from the annotations, the same method reaches 54.0% [95% CI 46.0–61.7].
2. **Source-publication leakage is large.** Many HPO annotations were curated from the same papers as the test
   cases. Without removing them, top-10 accuracy is 78.2%; with leave-publication-out, it is 43.4%. For 2,023 of
   10,345 cases, the disease had *no* annotations left, so to the ranker it is effectively undescribed.
3. **Simulation and real cases rank the methods differently.** In held-out simulation, simGIC (47.1%) and
   Resnik-BMA (44.7%) beat IC-weighted overlap (40.9%). On real cases, the order reverses: IC-weighted overlap
   54.0%, Resnik 50.9%, Resnik-BMA 44.6%, simGIC 15.6%. The explanation is measurable: 58% of real-case terms are
   *exact* annotations of the correct disease, because case reports and HPO annotations are curated with the same
   vocabulary. In simulation that figure is 40%. A method should not be chosen on simulation alone.
4. **Ontology structure helps when clinicians record vaguer terms.** When every term is replaced by its parent,
   exact-match baselines fall to about 1% top-10, while ontology-aware methods keep 19–27%.
5. **Specific features carry the diagnosis.** For the same patients and the same number of terms, the
   most-specific half of their features gives 50.3% top-10 with IC-weighted overlap, and the least-specific half
   gives 30.2%. The brief's
   own example (six common neurodevelopmental features) leaves 68–195 diseases tied for first place under
   overlap and Resnik.
6. **Common phenotypes do dominate.** Under Resnik, one richly annotated syndrome (Stolerman neurodevelopmental
   syndrome, 226 annotations) appears in a wrong top-10 for 22% of real cases. How often a disease wrongly appears
   correlates with its annotation count (ρ = 0.66).
7. **A principled fix for (6) failed, and the failure is informative.** A per-disease null-model correction
   (`resnik_null`), selected on simulated data, was the best method in simulation but halved Resnik's MRR on real
   cases. Diseases with published cases are far better annotated than average (median 49 vs 12 annotations, 84th
   percentile), so annotation richness acts as a real prior, and correcting for it discards signal. This also means
   literature-based benchmarks *overstate* performance for rarely reported disorders.
8. **Negated findings in case reports are not missing at random.** 44% of the features authors mark *absent* are
   features of the correct disease, against a 3.6% background rate. Authors report "no seizures" when seizures were
   expected. A likelihood-ratio model that treats absence as evidence against the disease therefore gets *worse*
   when given excluded terms (50.7% → 45.7%).

## Methods implemented

| Method | Idea |
|---|---|
| `overlap`, `ic_overlap` | Exact-term overlap (count / information-content weighted). No ontology. Baselines. |
| `resnik` | Mean best-match Resnik similarity, query → disease (Phenomizer-style) |
| `resnik_bma` | Symmetric best-match average |
| `simgic` | IC-weighted Jaccard of ancestor closures |
| `lr` | Naive-Bayes likelihood ratio with annotation frequencies, a noise term and excluded phenotypes |
| `resnik_null` | Resnik standardised against each disease's null distribution (post-hoc; see finding 7) |

Algorithmic note: Resnik for all diseases at once never forms pairwise term similarities. For each query term,
it walks the term's ancestors in ascending-IC order over a CSC closure matrix, and the reverse direction is a
single `maximum.reduceat` over the ancestor CSR. Every method scores all 8,463 diseases in 0.2–3 ms per query.
Fast paths are tested against brute-force implementations.

## Quick start

```bash
pip install -e ".[dev]"          # add [app] for the Streamlit demo
phenorank fetch-data --dest data # pinned HPO v2026-09-01 + phenopacket-store 0.1.27
phenorank verify-data --dest data
pytest                           # 61 tests, run on a bundled toy ontology (no download needed)

phenorank map "floppy baby" "wide spaced eyes"
phenorank rank "Seizures" "Hypotonia" "Microcephaly" --method lr --exclude "Hearing impairment"
phenorank benchmark --data data --out results   # ~20 min; --quick for a 2-min smoke run
streamlit run app/streamlit_app.py
```

## Repository layout

```
src/phenorank/
  ontology.py        OBO parser, alias resolution, ancestor/descendant closure in CSR
  annotations.py     phenotype.hpoa parser, frequency parsing
  knowledge_base.py  sparse disease×term matrices, IC, true-path propagation
  mapping.py         free text → HPO (exact, synonym, fuzzy)
  rankers.py         the seven methods + explanations
  cases.py           simulation protocols, phenopacket loader with leave-publication-out
  metrics.py         tie-aware top-k / MRR, cluster bootstrap, paired comparisons
  evaluation.py      evaluation loop and summaries
  analysis.py        hubness, specificity split, missing-information, selection bias
  benchmark.py       every experiment in the report, seeded
  report.py          figures + BENCHMARK.md
  data.py / cli.py   pinned downloads, checksums, cache, CLI
app/streamlit_app.py  interactive demo
tests/                pytest suite (toy ontology fixture)
results/              published benchmark outputs (CSV/JSON/figures/report)
data/manifest.json    SHA-256 + versions of the exact inputs used
```

## Limitations

The evaluation cases are published case reports, which over-represent severe, classic and well-studied
presentations. They are also curated in the same vocabulary as the knowledge base. The knowledge base is
OMIM-only and phenotype-only (no genotype, inheritance or onset). The text mapper is lexical, not clinical NLP.
`resnik_null` was designed after seeing results. See `docs/METHODS.md §5`.

## Possible next steps

* **Learned ranking.** Treat method scores, query IC and disease annotation count as features for a
  learning-to-rank model. Train on phenopackets split *by publication*, and test on a later phenopacket-store
  release.
* Model the reporting bias of excluded terms explicitly rather than treating absence as missing at random.
* Curate ASXL1/2/3 cases as phenopackets: release 0.1.27 contains none, so these disorders cannot yet be
  evaluated here.

## Data and citation

HPO: Gargano et al., *Nucleic Acids Res* 2024, https://hpo.jax.org. phenopacket-store (Monarch
Initiative): https://github.com/monarch-initiative/phenopacket-store. Respect both projects' license and citation
terms. Code: MIT.
