"""Learner snapshots: the units of Study 0 and Study 1.

* Natural pool: standard (L0) training from several seeds and recipes,
  snapshotted at fixed checkpoints. This pre-specified generating process
  defines the population the conclusions generalise to.
* Constructed deficits (positive control): from a well-trained learner,
  - stop_deficient: stop head reset to initialisation;
  - motion_deficient: move head shrunk toward initialisation, with the
    shrink factor chosen by bisection so its success rate matches the
    stop-deficient learner built from the same base.
"""

from __future__ import annotations

import numpy as np

from .diagnostics import FAILURE_TYPES, diagnose
from .lessons import Budget, make_lesson
from .seeding import derive_seed


def _diag(ctx, learner) -> dict:
    return diagnose(learner, ctx.env, ctx.probes["teaching"], ctx.tasks_by_id, ctx.spec,
                    ctx.lost_k, ctx.vis_thr).to_dict()


def pretrain(ctx, learner, seed: int, recipe_id: int, recipe: dict, checkpoints: list[int]) -> list[dict]:
    """Train with L0 in chunks; snapshot when cumulative units pass each checkpoint."""
    chunk = Budget(kind="units", amount=int(ctx.cfg["pretrain"]["chunk_units"]), grad_steps=ctx.budget.grad_steps)
    standard_weight = getattr(learner, "stop_weight", None)
    if standard_weight is not None and "stop_weight" in recipe:
        learner.stop_weight = float(recipe["stop_weight"])
    out, spent, k = [], 0, 0
    for cp in sorted(checkpoints):
        while spent < cp:
            rng = np.random.default_rng(derive_seed("pretrain", seed, recipe_id, k))
            spent += make_lesson("L0").apply(learner, ctx.env, ctx.labeler, ctx.lesson_tasks, chunk, rng,
                                             ctx.label_temperature).units
            k += 1
        if standard_weight is not None:
            recipe_weight, learner.stop_weight = learner.stop_weight, standard_weight
            out.append({"checkpoint": cp, "units": spent, "state": learner.snapshot()})
            learner.stop_weight = recipe_weight
        else:
            out.append({"checkpoint": cp, "units": spent, "state": learner.snapshot()})
    if standard_weight is not None:
        learner.stop_weight = standard_weight
    return out


def natural_pool(ctx) -> list[dict]:
    cached = ctx.load_cache("pool.pkl")
    if cached is not None:
        return cached
    pcfg = ctx.cfg["pretrain"]
    pool = []
    for seed in pcfg["seeds"]:
        for ri, recipe in enumerate(pcfg["recipes"]):
            learner = ctx.new_learner(init_seed=derive_seed("init", seed, ri))
            for cp in pretrain(ctx, learner, seed, ri, recipe, pcfg["checkpoints"]):
                ctx.learner.restore(cp["state"])
                diag = _diag(ctx, ctx.learner)
                pool.append(
                    {
                        "snapshot_id": f"s{seed}-r{ri}-c{cp['checkpoint']}",
                        "cluster": int(seed),
                        "recipe": ri,
                        "checkpoint": cp["checkpoint"],
                        "state": cp["state"],
                        "diag": diag,
                        "mode": diag["mode"],
                    }
                )
    ctx.save_cache("pool.pkl", pool)
    return pool


def select_balanced(pool: list[dict], per_mode: int, min_per_mode: int) -> tuple[list[dict], dict]:
    """Up to ``per_mode`` snapshots of each failure type, spread across clusters."""
    chosen, summary = [], {}
    for mode in FAILURE_TYPES:
        cands = [s for s in pool if s["mode"] == mode]
        summary[mode] = {"available": len(cands)}
        if len(cands) < min_per_mode:
            summary[mode]["selected"] = 0
            continue
        by_cluster: dict[int, list] = {}
        for s in cands:
            by_cluster.setdefault(s["cluster"], []).append(s)
        picked = []
        while len(picked) < per_mode and any(by_cluster.values()):
            for c in sorted(by_cluster):
                if by_cluster[c] and len(picked) < per_mode:
                    picked.append(by_cluster[c].pop(0))
        summary[mode]["selected"] = len(picked)
        chosen.extend(picked)
    return chosen, summary


def constructed_deficits(ctx, pool: list[dict], n_per_type: int, tol: float = 0.03) -> list[dict]:
    """Success-matched stop-deficient and motion-deficient learners."""
    if not hasattr(ctx.learner, "reset_stop_head"):
        raise NotImplementedError("constructed deficits need reset_stop_head / blend_move_head on the learner")
    bases = sorted(pool, key=lambda s: -s["diag"]["success_rate"])
    by_cluster, seen = [], set()
    for s in bases:  # best snapshot of each cluster first
        if s["cluster"] not in seen:
            by_cluster.append(s)
            seen.add(s["cluster"])
    first = {id(s) for s in by_cluster}
    bases = by_cluster + [s for s in bases if id(s) not in first]
    out = []
    learner = ctx.learner
    for i in range(n_per_type):
        base = bases[i % len(bases)]
        learner.restore(base["state"])
        learner.reset_stop_head()
        stop_state = learner.snapshot()
        stop_diag = _diag(ctx, learner)
        target = stop_diag["success_rate"]
        lo, hi = 0.0, 1.0
        best = None
        for _ in range(8):
            mid = (lo + hi) / 2
            learner.restore(base["state"])
            learner.blend_move_head(mid)
            d = _diag(ctx, learner)
            if best is None or abs(d["success_rate"] - target) < abs(best[1]["success_rate"] - target):
                best = (learner.snapshot(), d, mid)
            if abs(d["success_rate"] - target) <= tol:
                break
            if d["success_rate"] < target:
                lo = mid
            else:
                hi = mid
        motion_state, motion_diag, alpha = best
        tag = f"pc{i}-{base['snapshot_id']}"
        out.append({"snapshot_id": f"{tag}-stopdef", "cluster": base["cluster"], "mode": "stop_deficient",
                    "state": stop_state, "diag": stop_diag, "base": base["snapshot_id"]})
        out.append({"snapshot_id": f"{tag}-motiondef", "cluster": base["cluster"], "mode": "motion_deficient",
                    "state": motion_state, "diag": motion_diag, "base": base["snapshot_id"], "alpha": alpha})
    return out
