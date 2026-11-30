"""Study 1: effect map on natural snapshots (H1 crossover, H2 diagnostic value).

Every selected snapshot is branched into every lesson (within-snapshot
design), ``reps`` times, and evaluated on the same validation probes.
"""

from __future__ import annotations

import math

import numpy as np

from .. import stats
from ..branching import branch_snapshot
from ..diagnostics import FAILURE_TYPES
from ..snapshots import natural_pool, select_balanced
from .analysis import best_lessons, contrast, decide_contrasts, h2_regret, per_snapshot


def run(ctx) -> dict:
    ctx.set_log("study1")
    c1, analysis = ctx.cfg["study1"], ctx.cfg["analysis"]
    alpha, delta = float(analysis["alpha"]), float(analysis["delta_min"])
    lessons = list(c1.get("lessons", ["L0", "L1", "L2", "L3"]))
    pool = natural_pool(ctx)
    chosen, selection = select_balanced(pool, int(c1["per_mode"]), int(c1.get("min_per_mode", 2)))
    rows = []
    for snap in chosen:
        rows += branch_snapshot(ctx, snap, lessons, int(c1.get("reps", 1)), ctx.probes["eval"], "study1")
    snaps = per_snapshot(rows)

    table, best_overall, best_by_mode = best_lessons(snaps, lessons)
    effects_vs_l0 = {}
    for mode in sorted({s["mode"] for s in snaps}):
        grp = [s for s in snaps if s["mode"] == mode]
        effects_vs_l0[mode] = {}
        for l in lessons:
            if l == "L0":
                continue
            d = np.array([s["Y"][l] - s["Y"]["L0"] for s in grp])
            effects_vs_l0[mode][l] = {
                "mean": float(d.mean()),
                "ci95": stats.mean_ci(d, [s["cluster"] for s in grp], n_boot=int(analysis.get("n_boot", 2000)), seed=ctx.seed),
                "n": len(d),
            }

    primary = [contrast(snaps, c["a"], c["b"], c["m1"], c["m2"], analysis, seed=ctx.seed + i)
               for i, c in enumerate(c1.get("primary_contrasts", []))]
    primary = decide_contrasts(primary, alpha)
    decisions = [r["decision"] for r in primary]
    if "crossover" in decisions:
        h1 = "supported"
    elif decisions and all(d == "equivalent" for d in decisions):
        h1 = "falsified"
    elif not decisions or all(d == "insufficient" for d in decisions):
        h1 = "not_testable"
    else:
        h1 = "inconclusive"

    exploratory = []
    modes = sorted({s["mode"] for s in snaps})
    for i, a in enumerate(lessons):
        for b in lessons[i + 1:]:
            for j, m1 in enumerate(modes):
                for m2 in modes[j + 1:]:
                    r = contrast(snaps, a, b, m1, m2, analysis, seed=ctx.seed)
                    if r["status"] == "computed":
                        exploratory.append({k: r[k] for k in ("a", "b", "m1", "m2", "interaction", "ci95", "p_crossover")})

    h2 = h2_regret(snaps, lessons, analysis, seed=ctx.seed)
    sds = [r["sd_d"] for r in primary if r.get("status") == "computed" and math.isfinite(r.get("sd_d", float("nan")))]
    sigma_d = float(np.mean(sds)) if sds else float("nan")
    coverage = {}
    for k in FAILURE_TYPES:
        vals = [s["pre_profile"][k] for s in snaps]
        coverage[k] = [float(min(vals)), float(max(vals))] if vals else [0.0, 0.0]

    results = {
        "selection": selection,
        "n_snapshots": len(snaps),
        "lessons": lessons,
        "mean_Y": table,
        "effects_vs_L0": effects_vs_l0,
        "best_by_mode": best_by_mode,
        "best_overall": best_overall,
        "H1": {"decision": h1, "primary": primary},
        "H2": h2,
        "exploratory_contrasts": exploratory,
        "sigma_d_observed": sigma_d,
        "n_per_type_recommended": stats.n_per_type(sigma_d, delta, alpha) if math.isfinite(sigma_d) and sigma_d > 0 else None,
        "profile_coverage": coverage,
    }
    ctx.save_json("study1/results.json", results)
    return results
