"""Render benchmark outputs (CSV/JSON in ``out_dir``) into figures and BENCHMARK.md."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

METHODS = ["overlap", "ic_overlap", "resnik", "resnik_bma", "simgic", "lr", "resnik_null"]
LABELS = {"overlap": "Overlap count", "ic_overlap": "IC-weighted overlap", "resnik": "Resnik (q→d)",
          "resnik_bma": "Resnik BMA", "simgic": "simGIC", "lr": "Likelihood ratio",
          "lr_no_excluded": "Likelihood ratio (no excluded)", "resnik_null": "Resnik + hub correction*"}
# validated categorical palette, fixed order (dataviz reference palette, light mode, slots 1-6)
COLORS = dict(zip(METHODS, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]))
MARKERS = dict(zip(METHODS, ["o", "s", "D", "^", "v", "P", "X"]))
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def _style(ax, xlabel="", ylabel=""):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bdbdbd")
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel(xlabel, color=TEXT2, fontsize=9)
    ax.set_ylabel(ylabel, color=TEXT2, fontsize=9)


def _setup():
    plt.rcParams.update({"font.family": ["Inter", "DejaVu Sans"], "figure.dpi": 150, "savefig.dpi": 150,
                         "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlecolor": TEXT})


def fig_main(summary: pd.DataFrame, path: Path, metric: str = "top10"):
    conds = list(dict.fromkeys(summary["condition"]))
    fig, ax = plt.subplots(figsize=(8.6, 0.62 * len(conds) + 1.4))
    n = len(METHODS)
    for j, m in enumerate(METHODS):
        sub = summary[summary["method"] == m].set_index("condition").reindex(conds)
        y = [i + (j - (n - 1) / 2) * 0.11 for i in range(len(conds))]
        ax.errorbar(sub[metric], y, xerr=[sub[metric] - sub[f"{metric}_lo"], sub[f"{metric}_hi"] - sub[metric]],
                    fmt=MARKERS[m], color=COLORS[m], ms=5, elinewidth=1.2, capsize=0, label=LABELS[m],
                    markeredgecolor="white", markeredgewidth=0.6)
    ax.set_yticks(range(len(conds)))
    ax.set_yticklabels(conds, fontsize=8.5, color=TEXT)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    _style(ax, xlabel=f"{metric.replace('top', 'Top-')} accuracy (95% cluster-bootstrap CI)")
    ax.grid(False, axis="y")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.13 - 0.02 * (8 - len(conds))), ncol=4,
              fontsize=8, frameon=False)
    ax.set_title("Top-10 accuracy by evaluation protocol: optimistic simulation → independent cases", loc="left")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def fig_sweeps(sweeps: pd.DataFrame, path: Path, metric: str = "top10"):
    panels = [("n_terms", "Number of query terms"), ("noise_terms", "Unrelated noise terms added"),
              ("imprecision", "Probability a term is replaced by its parent"),
              ("phenopacket_keep_fraction", "Fraction of case terms kept (phenopackets)")]
    panels = [p for p in panels if p[0] in set(sweeps["factor"])]
    fig, axes = plt.subplots(1, len(panels), figsize=(3.3 * len(panels), 3.2), sharey=True)
    for ax, (factor, xl) in zip(axes, panels):
        sub = sweeps[sweeps["factor"] == factor]
        for m in METHODS:
            s = sub[sub["method"] == m].sort_values("level")
            ax.fill_between(s["level"], s[f"{metric}_lo"], s[f"{metric}_hi"], color=COLORS[m], alpha=0.12, lw=0)
            ax.plot(s["level"], s[metric], marker=MARKERS[m], color=COLORS[m], lw=2, ms=6, label=LABELS[m],
                    markeredgecolor="white", markeredgewidth=0.6)
        _style(ax, xlabel=xl)
        if factor == "phenopacket_keep_fraction":
            ax.invert_xaxis()
        ax.set_title({"n_terms": "Information available", "noise_terms": "Noise",
                      "imprecision": "Imprecision", "phenopacket_keep_fraction": "Missing information"}[factor],
                     loc="left")
    axes[0].set_ylabel("Top-10 accuracy", color=TEXT2, fontsize=9)
    axes[0].set_ylim(0, 1)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=7, fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def fig_specificity(spec: pd.DataFrame, path: Path, metric: str = "top10"):
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    order = ["nonspecific half", "specific half"]
    for m in METHODS:
        s = spec[spec["method"] == m].set_index("condition").reindex(order)
        ax.plot([0, 1], s[metric], color=COLORS[m], lw=2, marker=MARKERS[m], ms=6, label=LABELS[m],
                markeredgecolor="white", markeredgewidth=0.6)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Lowest-IC half of terms", "Highest-IC half of terms"], color=TEXT)
    ax.set_xlim(-0.3, 1.3)
    ax.set_ylim(0, 1)
    _style(ax, ylabel="Top-10 accuracy")
    ax.set_title("Same patients, same number of terms: specific vs nonspecific features", loc="left")
    ax.legend(fontsize=8, frameon=False, loc="upper left", ncol=2)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def _fmt_ci(row, m, pct=True):
    f = (lambda x: f"{100 * x:.1f}") if pct else (lambda x: f"{x:.3f}")
    return f"{f(row[m])} [{f(row[m + '_lo'])}, {f(row[m + '_hi'])}]"


def _table(summary: pd.DataFrame) -> str:
    rows = []
    for _, r in summary.iterrows():
        rows.append({"Method": LABELS.get(r["method"], r["method"]), "n": int(r["n_cases"]),
                     "Top-1 %": _fmt_ci(r, "top1"), "Top-5 %": _fmt_ci(r, "top5"),
                     "Top-10 %": _fmt_ci(r, "top10"), "MRR": _fmt_ci(r, "rr", pct=False),
                     "Median rank": f"{r['median_rank']:.0f}", "Mean ties": f"{r['mean_ties']:.0f}",
                     "Series-aware top-10 %": f"{100 * r['series_hit10']:.1f}"})
    return pd.DataFrame(rows).to_markdown(index=False)


def write_report(out_dir: str | Path) -> Path:
    out_dir = Path(out_dir)
    _setup()
    info = json.loads((out_dir / "run_info.json").read_text())
    summary = pd.read_csv(out_dir / "summary_main.csv")
    sweeps = pd.read_csv(out_dir / "sweeps.csv")
    comp = pd.read_csv(out_dir / "comparison_vs_ic_overlap_mrr.csv")
    hub = json.loads((out_dir / "hubness.json").read_text())
    size = pd.read_csv(out_dir / "rank_vs_size_correlation.csv")
    illus = json.loads((out_dir / "illustrative_query.json").read_text())
    figs = out_dir / "figures"
    figs.mkdir(exist_ok=True)
    fig_main(summary[summary["method"].isin(METHODS)], figs / "main_top10.png")
    fig_sweeps(sweeps, figs / "robustness_sweeps.png")
    spec_path = out_dir / "specificity.csv"
    if spec_path.exists():
        fig_specificity(pd.read_csv(spec_path), figs / "specificity.png")

    kb = info["knowledge_base"]
    L = []
    L.append("# Benchmark results\n")
    L.append(f"Generated by phenorank {info['package_version']} (seed {info['seed']}, "
             f"{info['n_boot']} bootstrap resamples, runtime {info['runtime_seconds']} s).\n")
    L.append("**Inputs.** HPO `{}`; annotations `{}` restricted to {} ({} diseases, {} annotations, median {:.0f} "
             "terms/disease); phenopacket-store `{}`.\n".format(
                 kb["hpo_version"], kb["annotation_version"], kb["databases"], kb["n_diseases"],
                 kb["n_annotations"], kb["median_terms_per_disease"], info.get("phenopacket_store", "not used")))
    L.append("> **Read this first.** Conditions A–D are *simulations derived from the same HPO annotations the "
             "rankers use*. They show how methods behave under controlled conditions; they are not clinical "
             "validation. Condition A is an optimistic upper bound and D a pessimistic bound. Conditions E–G use "
             "independently curated published case reports. Even those are only partly independent: HPO "
             "annotations are themselves curated from the literature, which is why F/G remove each case's own "
             "publication from the target disease's annotations. None of these numbers estimate diagnostic "
             "accuracy in a clinic.\n")
    L.append("Metrics are expectations under random tie-breaking (see `metrics.py`); CIs are 95% percentile "
             "bootstrap intervals resampling whole diseases (clusters), because cases of the same disease are "
             "not independent. *Series-aware top-10* also counts a hit when a disease from the same numbered OMIM "
             "series (e.g. another 'Developmental and epileptic encephalopathy N') is in the top 10.\n")
    L.append("![Top-10 accuracy by protocol](figures/main_top10.png)\n")
    for cond, sub in summary.groupby("condition", sort=False):
        L.append(f"### {cond}\n")
        L.append(f"{int(sub['n_cases'].iloc[0])} cases from {int(sub['n_clusters'].iloc[0])} diseases.\n")
        L.append(_table(sub) + "\n")
    if "phenopacket_stats" in info:
        st = info["phenopacket_stats"]
        L.append("### Leave-publication-out bookkeeping\n")
        L.append(f"{st['kept']} of {st['files']} phenopackets had a diagnosis in the knowledge base. For "
                 f"{st['cases_with_removed_annotations']} of them at least one annotation of the target disease was "
                 f"supported only by the case's own publication and was removed. For "
                 f"{st['cases_with_empty_profile']} cases the disease had *no* annotations left: from the "
                 "ranker's point of view it is an unknown disease, which no phenotype-matching method can rank. "
                 "Condition G excludes these.\n")

    L.append("## How much of each query is literally in the target's annotations?\n")
    L.append("*Exact coverage* = share of query terms that are direct annotations of the target disease (as the "
             "ranker sees it); *implied coverage* = share implied by the target's annotations through the ontology "
             "(the term or a descendant is annotated). Exact-match baselines can only use the first; "
             "ontology-aware methods can also exploit the remainder and partial (ancestor) matches.\n")
    cov = summary.drop_duplicates("condition")[["condition", "exact_coverage", "implied_coverage"]].copy()
    cov["exact_coverage"] = (100 * cov["exact_coverage"]).round(1)
    cov["implied_coverage"] = (100 * cov["implied_coverage"]).round(1)
    L.append(cov.rename(columns={"exact_coverage": "exact coverage %", "implied_coverage": "implied coverage %"})
             .to_markdown(index=False) + "\n")

    L.append("## Paired comparison against the strongest non-ontology baseline\n")
    L.append("Difference in MRR (method − IC-weighted overlap) on identical cases, with 95% cluster-bootstrap CI.\n")
    c = comp[comp["method"].isin(METHODS + ["lr_no_excluded"])].copy()
    c["method"] = c["method"].map(lambda x: LABELS.get(x, x))
    c["ΔMRR [95% CI]"] = c.apply(lambda r: f"{r['diff']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}]", axis=1)
    c["p"] = c["p"].map(lambda p: f"{p:.3g}")
    L.append(c[["condition", "method", "ΔMRR [95% CI]", "p"]].to_markdown(index=False) + "\n")

    hc = out_dir / "comparison_hub_correction_vs_resnik_mrr.csv"
    if hc.exists():
        h = pd.read_csv(hc)
        L.append("## Effect of the hub correction\n")
        L.append("\\* *Resnik + hub correction* was added **after** the first run of this benchmark, which showed "
                 "that richly annotated diseases dominate the top of Resnik rankings (see hubness below). Each "
                 "disease's score is standardised against its own score distribution for random query terms. "
                 "It has no fitted parameters. The choice between centring and standardising was made on a "
                 "separate simulated dev set (different seed and diseases), not on the phenopackets. Because the "
                 "idea came from inspecting these results, treat its numbers on conditions E–G as exploratory "
                 "until confirmed on a new case set (e.g. a later phenopacket-store release).\n")
        h["ΔMRR vs Resnik [95% CI]"] = h.apply(lambda r: f"{r['diff']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}]", axis=1)
        L.append(h[["condition", "ΔMRR vs Resnik [95% CI]", "p"]].to_markdown(index=False) + "\n")
        sb = info.get("annotation_selection_bias")
        if sb:
            L.append(f"**Why it fails on real cases.** Diseases with published cases are far better annotated than "
                     f"the average disease: median {sb['case_median']:.0f} annotations per case (per disease "
                     f"{sb['disease_median']:.0f}) against {sb['kb_median']:.0f} across the knowledge base; the "
                     f"average case's disease sits at the {sb['mean_percentile']:.0f}th percentile. Being richly "
                     "annotated is partly a *consequence* of being frequently diagnosed and reported, so it acts as "
                     "an informative prior. The hub correction removes exactly that prior. Simulated patients are "
                     "drawn uniformly over diseases, where the prior carries no information, so simulation rewards "
                     "the correction. Literature cases do the opposite, and also overstate how well any method "
                     "would do on rarely reported disorders.\n")

    if "excluded_terms" in info:
        ex = info["excluded_terms"]
        L.append("## Why excluded (absent) phenotypes hurt the likelihood-ratio model\n")
        L.append(f"In condition G, {ex['cases_with_excluded']} cases list {ex['n']} explicitly *absent* features. "
                 f"{ex['pct_implied_by_target']:.1f}% of them are features of the correct disease according to its "
                 f"annotations, against an average background rate of {ex['pct_background_rate']:.1f}% for the "
                 "same terms. Authors mostly report a negative finding when it is expected for the disorder "
                 "(\"no seizures\" in an epilepsy-gene paper). A model that reads absence as evidence against "
                 "the disease is therefore systematically misled. That is why *Likelihood ratio* scores below "
                 "*Likelihood ratio (no excluded)* on E–G. Negated phenotypes in case reports are not missing at "
                 "random.\n")

    L.append("## Robustness\n")
    L.append("Sweeps use the *held-out mixed* protocol (60% of query terms hidden from the target disease) on "
             "diseases with ≥20 annotations, plus random term removal from the independent phenopacket cases.\n")
    L.append("![Robustness sweeps](figures/robustness_sweeps.png)\n")
    sw = sweeps[sweeps["method"].isin(METHODS)].sort_values(["factor", "level"]).copy()
    sw["method"] = sw["method"].map(LABELS)
    piv = sw.pivot_table(index=["factor", "level"], columns="method", values="top10", sort=False)
    L.append("Top-10 accuracy (%):\n")
    L.append((100 * piv).round(1).to_markdown() + "\n")

    if spec_path.exists():
        spec = pd.read_csv(spec_path)
        L.append("## Specific versus nonspecific phenotypes\n")
        L.append("Each phenopacket case with ≥4 terms is split into its least informative half and most "
                 "informative half (by IC). Both queries have the same number of terms and the same patient.\n")
        ic = info.get("specificity_mean_query_ic", {})
        L.append(f"Mean query IC: nonspecific half {ic.get('nonspecific half', float('nan')):.2f}, specific half "
                 f"{ic.get('specific half', float('nan')):.2f} nats.\n")
        L.append("![Specificity](figures/specificity.png)\n")
        for cond, sub in spec[spec["method"].isin(METHODS)].groupby("condition", sort=False):
            L.append(f"**{cond}**\n")
            L.append(_table(sub) + "\n")

    L.append("## Do common phenotypes dominate the rankings?\n")
    L.append("For each method, how concentrated are the *incorrect* top-10 slots on a few diseases? Gini = 0 means "
             "spread evenly, 1 means one disease takes every slot. ρ is the Spearman correlation between how often "
             "a disease appears wrongly in a top 10 and its number of annotations.\n")
    hrows = []
    for cond, per in hub.items():
        for m in METHODS:
            h = per[m]
            top = h["hubs"][0]
            hrows.append({"condition": cond, "method": LABELS[m], "Gini": f"{h['gini']:.2f}",
                          "share of wrong slots taken by top 1% diseases": f"{100 * h['share_top1pct']:.1f}%",
                          "ρ(appearances, #annotations)": f"{h['spearman_appearances_vs_n_annotations']:.2f}",
                          "most frequent hub": f"{top['disease_name'][:45]} ({top['pct_of_cases']:.0f}% of cases, "
                                               f"{top['n_annotations']} ann.)"})
    L.append(pd.DataFrame(hrows).to_markdown(index=False) + "\n")
    L.append("Spearman correlation between the target's expected rank and the target disease's number of "
             "annotations (negative = well-annotated diseases are easier to find):\n")
    sz = size[size["method"].isin(METHODS)].copy()
    sz["method"] = sz["method"].map(LABELS)
    L.append(sz.pivot_table(index="condition", columns="method", values="spearman_rank_vs_target_size",
                            sort=False).round(2).to_markdown() + "\n")

    fail = out_dir / "worst_failures.csv"
    if fail.exists():
        L.append("## Worst failures (Resnik + hub correction, condition G)\n")
        L.append("Cases where the disease is still annotated after leave-publication-out but ranks lowest. "
                 "Inspecting these by hand is the starting point for error analysis.\n")
        L.append(pd.read_csv(fail).to_markdown(index=False) + "\n")

    L.append("## The illustrative query from the project brief\n")
    L.append("Developmental delay, intellectual disability, feeding difficulties, hypotonia, seizures, speech "
             "delay: six of the least specific features in HPO.\n")
    irows = []
    for m in METHODS:
        d = illus[m]
        asxl = "; ".join(f"{g}: {v['rank_range'][0]}–{v['rank_range'][1]}" if v["rank_range"][0] != v["rank_range"][1]
                         else f"{g}: {v['rank_range'][0]}" for g, v in d["asxl"].items())
        irows.append({"method": LABELS[m], "diseases tied for rank 1": d["n_tied_at_top"],
                      "top-ranked (first listed)": d["top5"][0]["disease_name"][:50],
                      "rank of ASXL-related disorders (range if tied)": asxl})
    L.append(pd.DataFrame(irows).to_markdown(index=False) + "\n")
    asxl_path = out_dir / "asxl_phenopackets.csv"
    if asxl_path.exists():
        a = pd.read_csv(asxl_path)
        a = a[a["method"].isin(METHODS)]
        if not len(a):
            L.append(f"phenopacket-store {info.get('phenopacket_store', '')} contains no cases with an "
                     "ASXL1/2/3-related diagnosis, so these disorders cannot be evaluated on independent cases "
                     "here. Curating ASXL cases as phenopackets would fill exactly this gap.\n")
        else:
            a["method"] = a["method"].map(LABELS)
            L.append("Published ASXL1/2/3 cases in phenopacket-store (leave-publication-out):\n")
            L.append(a.round(3).to_markdown(index=False) + "\n")

    L.append("## Speed\n")
    L.append(pd.DataFrame([{"method": LABELS.get(k, k), "ms per query (all diseases)": f"{v:.2f}"}
                           for k, v in info["ms_per_query"].items()]).to_markdown(index=False) + "\n")
    path = out_dir / "BENCHMARK.md"
    path.write_text("\n".join(L))
    return path
