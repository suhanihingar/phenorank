"""End-to-end benchmark: every experiment in the report is defined here.

Run with ``phenorank benchmark --data data --out results`` (or
``python scripts/run_benchmark.py``). All randomness flows from ``seed``.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from . import __version__
from .analysis import annotation_selection_bias, hubness, rank_vs_annotation_count, specificity_split, subsample_terms, worst_failures
from .cases import SimulationConfig, eligible_diseases, load_phenopackets, phenopacket_version, simulate
from .data import load_kb
from .evaluation import compare_methods, evaluate, summarize
from .rankers import LikelihoodRatioRanker, build_rankers, prepare_query

METHOD_ORDER = ["overlap", "ic_overlap", "resnik", "resnik_bma", "simgic", "lr", "resnik_null"]
ILLUSTRATIVE_QUERY = {  # the six features from the project brief
    "Developmental delay": "HP:0001263", "Intellectual disability": "HP:0001249",
    "Feeding difficulties": "HP:0011968", "Hypotonia": "HP:0001252", "Seizures": "HP:0001250",
    "Speech delay": "HP:0000750",
}
ASXL_DISEASES = {"OMIM:605039": "ASXL1", "OMIM:617190": "ASXL2", "OMIM:615485": "ASXL3"}


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run(data_dir: str | Path, out_dir: str | Path, n_sim: int = 1500, n_boot: int = 2000, seed: int = 20261127,
        quick: bool = False) -> dict:
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if quick:
        n_sim, n_boot = 200, 200
    t0 = time.time()
    kb = load_kb(data_dir)
    rankers = build_rankers(kb, METHOD_ORDER)
    lr_noexc = LikelihoodRatioRanker(kb)
    lr_noexc.name, lr_noexc.uses_excluded = "lr_no_excluded", False
    rankers_pp = {**rankers, "lr_no_excluded": lr_noexc}
    rng = np.random.default_rng(seed)
    info = {"package_version": __version__, "seed": seed, "n_sim": n_sim, "n_boot": n_boot,
            "knowledge_base": kb.summary()}
    _log(f"knowledge base: {info['knowledge_base']}")

    frames: dict[str, pd.DataFrame] = {}
    tops_store: dict[str, tuple] = {}

    def run_cond(name, cases, rk=rankers):
        _log(f"{name}: {len(cases)} cases")
        df, tops = evaluate(rk, cases, kb, condition=name)
        frames[name] = df
        tops_store[name] = (tops, cases)
        return df

    # ---------------------------------------------------------------- E1 main brackets (simulated)
    eligible = eligible_diseases(kb, 6)
    sim_d = rng.choice(eligible, size=min(n_sim, len(eligible)), replace=False)
    sims = {
        "A. in-sample (optimistic)": SimulationConfig(protocol="in_sample"),
        "B. held-out mixed": SimulationConfig(protocol="held_out", hidden_share=0.6),
        "C. held-out mixed + noise/imprecision": SimulationConfig(protocol="held_out", hidden_share=0.6,
                                                                   imprecision=0.25, noise=1),
        "D. held-out strict (pessimistic)": SimulationConfig(protocol="held_out", hidden_share=1.0),
    }
    sim_meta = {}
    for i, (name, cfg) in enumerate(sims.items()):
        run_cond(name, simulate(kb, cfg, sim_d, seed=seed + i))
        sim_meta[name] = asdict(cfg)
    info["simulation_configs"] = sim_meta

    # ---------------------------------------------------------------- E1 independent cases
    pp_path = data_dir / "all_phenopackets.zip"
    have_pp = pp_path.exists()
    if have_pp:
        info["phenopacket_store"] = phenopacket_version(pp_path)
        pp_naive, st_naive = load_phenopackets(kb, pp_path, leave_publication_out=False)
        pp_lpo, st_lpo = load_phenopackets(kb, pp_path, leave_publication_out=True)
        info["phenopacket_stats"] = st_lpo
        if quick:
            idx = rng.choice(len(pp_lpo), 600, replace=False)
            pp_naive, pp_lpo = [pp_naive[i] for i in idx], [pp_lpo[i] for i in idx]
        run_cond("E. phenopackets, naive", pp_naive, rankers_pp)
        df_lpo = run_cond("F. phenopackets, leave-publication-out (all)", pp_lpo, rankers_pp)
        represented = [c for c in pp_lpo if not (c.override and not next(iter(c.override.values())))]
        rep_ids = {c.case_id for c in represented}
        frames["G. phenopackets, leave-publication-out (disease still annotated)"] = (
            df_lpo[df_lpo["case_id"].isin(rep_ids)].assign(
                condition="G. phenopackets, leave-publication-out (disease still annotated)"))
        info["n_unrepresented_after_lpo"] = len(pp_lpo) - len(represented)
        info["annotation_selection_bias"] = annotation_selection_bias(kb, pp_naive)

    main = pd.concat(frames.values(), ignore_index=True)
    summary = summarize(main, n_boot=n_boot, seed=seed)
    comparisons = compare_methods(main, reference="ic_overlap", metric="rr", n_boot=n_boot, seed=seed)
    comparisons_top10 = compare_methods(main, reference="ic_overlap", metric="top10", n_boot=n_boot, seed=seed)
    comparisons_resnik = compare_methods(main[main["method"].isin(["resnik", "resnik_null"])], reference="resnik",
                                         metric="rr", n_boot=n_boot, seed=seed)

    # ---------------------------------------------------------------- E2 simulated sweeps
    sweep_rows = []
    big = eligible_diseases(kb, 20)
    sweep_d = rng.choice(big, size=min(n_sim, len(big)), replace=False)
    base = dict(protocol="held_out", hidden_share=0.6, hide_fraction=0.6)
    sweeps = {
        "n_terms": [(k, SimulationConfig(**base, n_terms=k)) for k in (1, 2, 3, 5, 8, 12)],
        "noise_terms": [(n, SimulationConfig(**base, noise=n)) for n in (0, 1, 2, 4, 8)],
        "imprecision": [(p, SimulationConfig(**base, imprecision=p)) for p in (0.0, 0.25, 0.5, 0.75, 1.0)],
    }
    for factor, grid in sweeps.items():
        for j, (level, cfg) in enumerate(grid):
            cases = simulate(kb, cfg, sweep_d, seed=seed + 100 + j)
            _log(f"sweep {factor}={level}")
            df, _ = evaluate(rankers, cases, kb, condition=f"{factor}={level}")
            s = summarize(df, n_boot=max(200, n_boot // 4), seed=seed)
            s["factor"], s["level"] = factor, level
            sweep_rows.append(s)

    # ---------------------------------------------------------------- E3 independent-case robustness
    if have_pp:
        for j, keep in enumerate((1.0, 0.75, 0.5, 0.25)):
            cases = subsample_terms(represented, keep, seed=seed + 200 + j)
            _log(f"phenopacket missing-information keep={keep}")
            df, _ = evaluate(rankers, cases, kb, condition=f"keep={keep}")
            s = summarize(df, n_boot=max(200, n_boot // 4), seed=seed)
            s["factor"], s["level"] = "phenopacket_keep_fraction", keep
            sweep_rows.append(s)
        low, high = specificity_split(represented, kb)
        spec_frames = []
        for tag, cases in (("nonspecific half", low), ("specific half", high)):
            _log(f"specificity: {tag}")
            df, _ = evaluate(rankers, cases, kb, condition=tag)
            spec_frames.append(df)
        spec_df = pd.concat(spec_frames, ignore_index=True)
        spec_summary = summarize(spec_df, n_boot=n_boot, seed=seed)
        spec_ic = spec_df.groupby("condition")["mean_query_ic"].mean().to_dict()
    sweeps_df = pd.concat(sweep_rows, ignore_index=True)

    # ---------------------------------------------------------------- E4/E5 error analysis
    hub_conditions = ["A. in-sample (optimistic)", "B. held-out mixed"]
    if have_pp:
        hub_conditions.append("F. phenopackets, leave-publication-out (all)")
    hub = {}
    for cond in hub_conditions:
        tops, cases = tops_store[cond]
        hub[cond] = {m: hubness(tops[m], cases, kb) for m in METHOD_ORDER}
    size_corr = rank_vs_annotation_count(main)
    g_name = "G. phenopackets, leave-publication-out (disease still annotated)"
    failures = worst_failures(frames[g_name], kb, "resnik_null") if have_pp else None
    if have_pp:
        # reporting bias of excluded (absent) features: how often are they features of the true disease?
        implied, bgr = [], []
        for c in represented:
            prof = (c.override or {}).get(c.target, kb.profiles[c.target])
            clos = {a for t in prof for a in kb.ontology.ancestors(t).tolist()}
            for e in c.excluded:
                implied.append(e in clos)
                bgr.append(kb.term_count[e] / kb.n_diseases)
        info["excluded_terms"] = {"n": len(implied), "pct_implied_by_target": 100 * float(np.mean(implied)),
                                  "pct_background_rate": 100 * float(np.mean(bgr)),
                                  "cases_with_excluded": int(sum(1 for c in represented if c.excluded))}

    # ---------------------------------------------------------------- E6 illustrative query + ASXL cases
    q = prepare_query(kb, list(ILLUSTRATIVE_QUERY.values()))
    illus = {}
    for m, r in rankers.items():
        s = r.score(q)
        from .metrics import rank_counts
        top = r.rank(q, 5)
        tie_at_top = int(np.sum(np.isclose(s, s.max())))
        asxl = {}
        for did, gene in ASXL_DISEASES.items():
            if did in kb.dindex:
                g, e = rank_counts(s, kb.dindex[did])
                asxl[gene] = {"disease": kb.disease_names[kb.dindex[did]], "rank_range": [g + 1, g + e + 1]}
        illus[m] = {"top5": top, "n_tied_at_top": tie_at_top, "asxl": asxl}
    asxl_pp = None
    if have_pp:
        f = frames["F. phenopackets, leave-publication-out (all)"]
        asxl_pp = f[f["target"].isin(ASXL_DISEASES)].groupby(["target", "method"]).agg(
            n=("rr", "size"), top10=("top10", "mean"), rr=("rr", "mean")).reset_index()

    # ---------------------------------------------------------------- write outputs
    timing = {name: df.attrs.get("seconds_per_query", {}) for name, df in frames.items() if df.attrs}
    info["ms_per_query"] = {m: 1000 * float(np.mean([t[m] for t in timing.values() if m in t]))
                            for m in rankers_pp}
    info["runtime_seconds"] = round(time.time() - t0, 1)
    summary.to_csv(out_dir / "summary_main.csv", index=False)
    comparisons.to_csv(out_dir / "comparison_vs_ic_overlap_mrr.csv", index=False)
    comparisons_top10.to_csv(out_dir / "comparison_vs_ic_overlap_top10.csv", index=False)
    comparisons_resnik.to_csv(out_dir / "comparison_hub_correction_vs_resnik_mrr.csv", index=False)
    sweeps_df.to_csv(out_dir / "sweeps.csv", index=False)
    size_corr.to_csv(out_dir / "rank_vs_size_correlation.csv", index=False)
    main.to_csv(out_dir / "per_case_main.csv.gz", index=False, compression="gzip")
    (out_dir / "hubness.json").write_text(json.dumps(hub, indent=2))
    (out_dir / "illustrative_query.json").write_text(json.dumps(illus, indent=2))
    if have_pp:
        spec_summary.to_csv(out_dir / "specificity.csv", index=False)
        failures.to_csv(out_dir / "worst_failures.csv", index=False)
        asxl_pp.to_csv(out_dir / "asxl_phenopackets.csv", index=False)
        info["specificity_mean_query_ic"] = spec_ic
    (out_dir / "run_info.json").write_text(json.dumps(info, indent=2, default=str))

    from .report import write_report
    write_report(out_dir)
    _log(f"done in {info['runtime_seconds']} s")
    return info
