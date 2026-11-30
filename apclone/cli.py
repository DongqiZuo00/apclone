"""Command line: ``python -m apclone <command>``."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from . import stats


def _run(args) -> int:
    from .report import write_report
    from .studies import study0, study1, study2, study3
    from .studies.common import Context, load_config

    cfg = load_config(args.config)
    ctx = Context(cfg, args.out)
    wanted = [s.strip() for s in args.studies.split(",") if s.strip()]
    t0 = time.perf_counter()
    res = {}
    for s in wanted:
        print(f"[apclone] study {s} ...", flush=True)
        t = time.perf_counter()
        res[s] = {"0": study0, "1": study1, "2": study2, "3": study3}[s].run(ctx)
        print(f"[apclone] study {s} done in {time.perf_counter() - t:.1f} s", flush=True)
    meta = {"config": args.config, "backend": ctx.backend, "seed": ctx.seed, "seconds": time.perf_counter() - t0}
    path = write_report(ctx.out, res.get("0") or ctx.load_json("study0/results.json"),
                        res.get("1") or ctx.load_json("study1/results.json"),
                        res.get("2") or ctx.load_json("study2/results.json"),
                        res.get("3") or ctx.load_json("study3/results.json"), meta)
    print(f"[apclone] report: {path}")
    return 0


def _power(args) -> int:
    rows = [{"sigma_d": s, **{f"delta={d}": stats.n_per_type(s, d, args.alpha, args.power) for d in args.delta}}
            for s in args.sigma]
    print(json.dumps(rows, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="apclone", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run studies in order and write REPORT.md")
    r.add_argument("--config", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--studies", default="0,1,2,3")
    r.set_defaults(func=_run)
    w = sub.add_parser("power", help="sample size per failure type for the H1 contrast")
    w.add_argument("--sigma", type=float, nargs="+", default=[0.03, 0.05, 0.08])
    w.add_argument("--delta", type=float, nargs="+", default=[0.05, 0.08])
    w.add_argument("--alpha", type=float, default=0.05)
    w.add_argument("--power", type=float, default=0.80)
    w.set_defaults(func=_power)
    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
