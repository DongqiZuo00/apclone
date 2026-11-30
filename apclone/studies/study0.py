"""Study 0: is the measurement instrument trustworthy?

1. Determinism and clone independence: the same branch twice gives identical
   outcomes; branching never changes the parent.
2. Outcome proxy validity: geometric success vs ground truth (toy) or human
   labels (real backends; a CSV is exported for annotation) -> Cohen's kappa.
3. A/A: same snapshot, same lesson, different seeds -> noise floor sigma and
   the false-positive rate of the Study 1 test procedure.
4. Positive control: success-matched constructed deficits must show the
   predicted crossover (L3 helps stop-deficient, L2 helps motion-deficient).
5. Negative control: L0 vs L0p (same distribution) must show no effect.
"""

from __future__ import annotations

import csv
import math

import numpy as np

from .. import stats
from ..branching import branch_snapshot, run_branch
from ..evaluation import evaluate
from ..outcome import near_answerable
from ..seeding import derive_seed
from ..snapshots import constructed_deficits, natural_pool
from .analysis import per_snapshot


def _spread(pool: list[dict], k: int) -> list[dict]:
    """k snapshots spread over clusters and checkpoints."""
    ordered = sorted(pool, key=lambda s: (s["checkpoint"], s["cluster"], s.get("recipe", 0)))
    if k >= len(ordered):
        return ordered
    idx = np.linspace(0, len(ordered) - 1, k).round().astype(int)
    return [ordered[i] for i in idx]


def check_determinism(ctx, snap: dict) -> dict:
    probes = ctx.probes["eval"]
    ctx.learner.restore(snap["state"])
    v_before = evaluate(ctx.learner, ctx.env, probes, ctx.tasks_by_id, ctx.spec).outcomes.tolist()
    seed = derive_seed("determinism", snap["snapshot_id"])
    r1 = run_branch(ctx, snap["state"], "L0", seed, probes)
    r2 = run_branch(ctx, snap["state"], "L0", seed, probes)
    ctx.learner.restore(snap["state"])
    v_after = evaluate(ctx.learner, ctx.env, probes, ctx.tasks_by_id, ctx.spec).outcomes.tolist()
    return {
        "identical_branches": r1["outcomes"] == r2["outcomes"] and r1["usage"] == r2["usage"],
        "parent_unchanged": v_before == v_after,
        "seconds_per_branch": float((r1["seconds_train"] + r1["seconds_eval"] + r2["seconds_train"] + r2["seconds_eval"]) / 2),
        "units_per_branch": r1["usage"]["units"],
    }


def proxy_validation(ctx, pool: list[dict], n_frames: int) -> dict:
    frames = []
    for snap in _spread(pool, min(len(pool), 6)):
        ctx.learner.restore(snap["state"])
        res = evaluate(ctx.learner, ctx.env, ctx.probes["eval"], ctx.tasks_by_id, ctx.spec, keep_episodes=True)
        for task, ep in res.episodes:
            frames.append((snap["snapshot_id"], task, ep.final_pose))
    rng = np.random.default_rng(derive_seed("frames", ctx.seed))
    pick = rng.choice(len(frames), size=min(n_frames, len(frames)), replace=False)
    proxy, truth, rows = [], [], []
    for i in pick:
        sid, task, pose = frames[i]
        p = near_answerable(ctx.env, task, pose, ctx.spec)
        t = ctx.env.ground_truth_answerable(task, pose)
        proxy.append(int(p))
        truth.append(None if t is None else int(t))
        rows.append({"frame_id": f"f{i}", "snapshot_id": sid, "task_id": task.task_id, "question": task.question,
                     "pose": np.asarray(pose).round(4).tolist(), "proxy_success": int(p),
                     "human_answerable": "" if t is None else int(t)})
    sheet = ctx.study_dir("study0") / "annotation_sheet.csv"
    with open(sheet, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    if any(t is None for t in truth):
        return {"status": "needs_human_labels", "sheet": str(sheet), "n": len(rows)}
    return {"status": "computed", "kappa": stats.cohen_kappa(proxy, truth), "agreement": float(np.mean(np.array(proxy) == np.array(truth))),
            "proxy_rate": float(np.mean(proxy)), "truth_rate": float(np.mean(truth)), "n": len(rows), "sheet": str(sheet)}


def aa_test(ctx, pool: list[dict], n_snaps: int, n_seeds: int, alpha: float) -> dict:
    snaps = _spread(pool, n_snaps)
    V, outcomes = [], []
    for snap in snaps:
        vs, outs = [], []
        for s in range(n_seeds):
            row = run_branch(ctx, snap["state"], "L0", derive_seed("aa", snap["snapshot_id"], s), ctx.probes["eval"])
            row.update(study="study0-aa", snapshot_id=snap["snapshot_id"], cluster=snap["cluster"], rep=s)
            ctx.log(row)
            vs.append(row["V"])
            outs.append(np.array(row["outcomes"], dtype=float))
        V.append(vs)
        outcomes.append(outs)
    V = np.array(V)
    sigma_branch = float(np.sqrt(np.mean(V.var(axis=1, ddof=1)))) if n_seeds > 1 else float("nan")
    rng = np.random.default_rng(derive_seed("aa-sim", ctx.seed))
    n_sims = 400
    rejections, min_p = 0, None
    for _ in range(n_sims):
        d = []
        for i in range(len(snaps)):
            a, b = rng.choice(n_seeds, size=2, replace=False)
            d.append(V[i, a] - V[i, b])
        p = stats.signflip_pvalue(d, "two-sided")
        rejections += p < alpha
    n = len(snaps)
    min_p = 2.0 / 2**n if n <= 14 else 0.0
    naive_rej, naive_n = 0, 0
    for outs in outcomes:  # probe-level test, which wrongly treats probes as the unit
        for a in range(n_seeds):
            for b in range(a + 1, n_seeds):
                diff = outs[a] - outs[b]
                sd = diff.std(ddof=1)
                naive_n += 1
                if sd == 0:
                    continue
                z = diff.mean() / (sd / math.sqrt(len(diff)))
                naive_rej += 2 * (1 - stats._N.cdf(abs(z))) < alpha
    fpr = rejections / n_sims
    se = math.sqrt(alpha * (1 - alpha) / n_sims)
    if min_p >= alpha:
        status = "underpowered"
    else:
        status = "pass" if fpr <= alpha + 2 * se else "fail"
    return {
        "n_snapshots": n,
        "n_seeds": n_seeds,
        "sigma_branch": sigma_branch,
        "sigma_diff_within_snapshot": sigma_branch * math.sqrt(2) if math.isfinite(sigma_branch) else float("nan"),
        "fpr_unit_level": fpr,
        "min_achievable_p": min_p,
        "fpr_probe_level_naive": naive_rej / max(naive_n, 1),
        "status": status,
    }


def positive_control(ctx, pool: list[dict], cfg0: dict, analysis: dict) -> dict:
    built = constructed_deficits(ctx, pool, int(cfg0["pc_per_type"]))
    rows = []
    for snap in built:
        rows += branch_snapshot(ctx, snap, cfg0.get("pc_lessons", ["L2", "L3"]), int(cfg0.get("pc_reps", 1)),
                                ctx.probes["eval"], "study0-pc", seed_label="pc")
    snaps = {s["snapshot_id"]: s for s in per_snapshot(rows)}
    # Each base yields one stop-deficient and one motion-deficient learner, so
    # the interaction is estimated within base (paired), base = unit.
    per_base = []
    for b in built:
        if b["mode"] != "stop_deficient":
            continue
        sd = snaps[b["snapshot_id"]]
        md = snaps[b["snapshot_id"].replace("-stopdef", "-motiondef")]
        d_stop = sd["Y"]["L3"] - sd["Y"]["L2"]
        d_motion = md["Y"]["L3"] - md["Y"]["L2"]
        per_base.append({"base": b["base"], "d_stop": d_stop, "d_motion": d_motion, "interaction": d_stop - d_motion})
    inter = np.array([p["interaction"] for p in per_base])
    pre = {m: float(np.mean([s["diag"]["success_rate"] for s in built if s["mode"] == m]))
           for m in ("stop_deficient", "motion_deficient")}
    res = {
        "n_bases": len(per_base),
        "per_base": per_base,
        "tau_stop_deficient": float(np.mean([p["d_stop"] for p in per_base])),
        "tau_motion_deficient": float(np.mean([p["d_motion"] for p in per_base])),
        "interaction": float(inter.mean()) if len(inter) else float("nan"),
        "ci95": stats.mean_ci(inter, alpha=0.05),
        "p_greater": stats.signflip_pvalue(inter, "greater"),
        "p_crossover": max(stats.signflip_pvalue([p["d_stop"] for p in per_base], "greater"),
                           stats.signflip_pvalue([p["d_motion"] for p in per_base], "less")),
        "sd_d": float(np.std([p["d_stop"] for p in per_base] + [p["d_motion"] for p in per_base], ddof=1))
        if len(per_base) > 1 else float("nan"),
        "pre_success": pre,
    }
    if len(per_base) < 2:
        res["gate"] = "insufficient"
    else:
        res["gate"] = "pass" if res["ci95"][0] > 0 else "fail"
    return res


def negative_control(ctx, pool: list[dict], cfg0: dict, analysis: dict) -> dict:
    rows = []
    for snap in _spread(pool, int(cfg0["nc_snapshots"])):
        rows += branch_snapshot(ctx, snap, ["L0", "L0p"], int(cfg0.get("nc_reps", 1)), ctx.probes["eval"],
                                "study0-nc", seed_label="nc")
    snaps = per_snapshot(rows)
    d = np.array([s["Y"]["L0"] - s["Y"]["L0p"] for s in snaps])
    clusters = [s["cluster"] for s in snaps]
    ci = stats.mean_ci(d, clusters, n_boot=int(analysis.get("n_boot", 2000)), seed=ctx.seed)
    p = stats.signflip_pvalue(d, "two-sided")
    return {"n": len(d), "mean_diff": float(d.mean()), "ci95": ci, "p": p,
            "gate": "pass" if ci[0] <= 0 <= ci[1] else "fail"}


def run(ctx) -> dict:
    ctx.set_log("study0")
    cfg0, analysis = ctx.cfg["study0"], ctx.cfg["analysis"]
    alpha = float(analysis["alpha"])
    pool = natural_pool(ctx)
    det = check_determinism(ctx, pool[len(pool) // 2])
    proxy = proxy_validation(ctx, pool, int(cfg0["annotation_frames"]))
    aa = aa_test(ctx, pool, int(cfg0["aa_snapshots"]), int(cfg0["aa_seeds"]), alpha)
    pc = positive_control(ctx, pool, cfg0, analysis)
    nc = negative_control(ctx, pool, cfg0, analysis)
    kappa_min = float(cfg0.get("kappa_min", 0.6))
    if proxy["status"] == "computed":
        proxy_gate = "pass" if proxy["kappa"] >= kappa_min else "fail"
    else:
        proxy_gate = "pending_human_labels"
    gates = {
        "determinism": "pass" if det["identical_branches"] and det["parent_unchanged"] else "fail",
        "proxy_kappa": proxy_gate,
        "aa_false_positive_rate": aa["status"],
        "positive_control": pc["gate"],
        "negative_control": nc["gate"],
    }
    sd_candidates = [x for x in (aa.get("sigma_diff_within_snapshot"), pc.get("sd_d")) if x is not None and math.isfinite(x)]
    sigma_d = max(sd_candidates) if sd_candidates else float("nan")
    delta = float(analysis["delta_min"])
    power = {"sigma_d_used": sigma_d,
             "n_per_type": stats.n_per_type(sigma_d, delta, alpha) if math.isfinite(sigma_d) and sigma_d > 0 else None}
    results = {"pool_size": len(pool), "determinism": det, "proxy": proxy, "aa": aa,
               "positive_control": pc, "negative_control": nc, "power": power, "gates": gates,
               "all_gates_pass": all(v == "pass" for v in gates.values())}
    ctx.save_json("study0/results.json", results)
    return results
