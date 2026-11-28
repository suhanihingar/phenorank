"""Command-line interface: ``phenorank <command>``."""

from __future__ import annotations

import argparse
import json
import sys

from . import __version__


def _cmd_fetch(a):
    from .data import fetch
    path = fetch(a.dest, a.hpo_release, a.phenopacket_release, include_phenopackets=not a.no_phenopackets,
                 force=a.force)
    print(f"wrote {path}")


def _cmd_verify(a):
    from .data import verify
    problems = verify(a.dest, a.manifest)
    print("\n".join(problems) if problems else "all files match the manifest")
    return 1 if problems else 0


def _cmd_info(a):
    from .data import load_kb
    print(json.dumps(load_kb(a.data).summary(), indent=2))


def _cmd_map(a):
    from .data import load_kb
    from .mapping import PhenotypeMapper
    mapper = PhenotypeMapper(load_kb(a.data).ontology)
    for text in a.text:
        print(f"{text!r}")
        for m in mapper.map(text, n=a.n):
            print(f"  {m.score:.2f}  {m.term_id}  {m.term_name}  [{m.method}: {m.matched_text}]")


def _cmd_rank(a):
    from .data import load_kb
    from .mapping import PhenotypeMapper
    from .rankers import build_rankers, prepare_query
    kb = load_kb(a.data)
    mapper = PhenotypeMapper(kb.ontology)

    def resolve(items):
        ids = []
        for text in items:
            hits = mapper.map(text, n=1)
            if not hits:
                print(f"! could not map {text!r}", file=sys.stderr)
                continue
            h = hits[0]
            flag = "" if h.method != "fuzzy" else "   <-- fuzzy match, please verify"
            print(f"  {text!r} -> {h.term_id} {h.term_name}{flag}", file=sys.stderr)
            ids.append(h.term_id)
        return ids

    q = prepare_query(kb, resolve(a.phenotypes), resolve(a.exclude or []))
    for w in q.warnings:
        print(f"! {w}", file=sys.stderr)
    ranker = build_rankers(kb, [a.method])[a.method]
    res = ranker.rank(q, a.top)
    if a.json:
        print(json.dumps(res, indent=2))
        return
    print(f"\n{'rank':>4}  {'score':>8}  disease")
    for r in res:
        print(f"{r['rank']:>4}  {r['score']:>8.3f}  {r['disease_id']}  {r['disease_name']}")
    if a.explain and res:
        d = kb.dindex[res[0]["disease_id"]]
        print(f"\nwhy {res[0]['disease_name']}?")
        for row in ranker.explain(q, d):
            print("  " + " | ".join(f"{k}={v:.2f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()))


def _cmd_benchmark(a):
    from .benchmark import run
    run(a.data, a.out, n_sim=a.n_sim, n_boot=a.n_boot, seed=a.seed, quick=a.quick)


def main(argv=None):
    from .data import HPO_RELEASE, PHENOPACKET_RELEASE
    from .rankers import RANKERS
    p = argparse.ArgumentParser(prog="phenorank", description=__doc__)
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("fetch-data", help="download pinned HPO + phenopacket-store releases")
    s.add_argument("--dest", default="data")
    s.add_argument("--hpo-release", default=HPO_RELEASE)
    s.add_argument("--phenopacket-release", default=PHENOPACKET_RELEASE)
    s.add_argument("--no-phenopackets", action="store_true")
    s.add_argument("--force", action="store_true")
    s.set_defaults(func=_cmd_fetch)

    s = sub.add_parser("verify-data", help="check data files against manifest checksums")
    s.add_argument("--dest", default="data")
    s.add_argument("--manifest", default=None)
    s.set_defaults(func=_cmd_verify)

    s = sub.add_parser("info", help="summarise the knowledge base")
    s.add_argument("--data", default="data")
    s.set_defaults(func=_cmd_info)

    s = sub.add_parser("map", help="map free text to HPO terms")
    s.add_argument("text", nargs="+")
    s.add_argument("--data", default="data")
    s.add_argument("-n", type=int, default=5)
    s.set_defaults(func=_cmd_map)

    s = sub.add_parser("rank", help="rank diseases for a set of phenotypes (text or HP: ids)")
    s.add_argument("phenotypes", nargs="+")
    s.add_argument("--exclude", nargs="*", help="phenotypes explicitly absent")
    s.add_argument("--method", default="resnik", choices=sorted(RANKERS))
    s.add_argument("--top", type=int, default=10)
    s.add_argument("--data", default="data")
    s.add_argument("--explain", action="store_true")
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=_cmd_rank)

    s = sub.add_parser("benchmark", help="run the full evaluation and write a report")
    s.add_argument("--data", default="data")
    s.add_argument("--out", default="results")
    s.add_argument("--n-sim", type=int, default=1500)
    s.add_argument("--n-boot", type=int, default=2000)
    s.add_argument("--seed", type=int, default=20261127)
    s.add_argument("--quick", action="store_true")
    s.set_defaults(func=_cmd_benchmark)

    a = p.parse_args(argv)
    return a.func(a) or 0


if __name__ == "__main__":
    raise SystemExit(main())
