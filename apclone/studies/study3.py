"""Study 3: real-robot validation of H4 (Franka + wrist camera).

Three steps, all file-based so the lab can run the robot by hand:

1. ``make_sheet``     a randomised run sheet: starts x policies x reps, with
                      the policy order shuffled within each start.
2. (robot)            operators fill success / failure_type / pose_error_mm,
                      blind to the policy name if possible.
   ``simulate_sheet`` fills the sheet in a domain-shifted toy world
                      (2x observation noise, actuation noise) to test the
                      analysis end to end without hardware.
3. ``analyze_sheet``  paired by start pose: differences between policies,
                      whether the simulation ranking holds, and how close the
                      real failure-type mix is to the simulated one.
"""

from __future__ import annotations

import csv
import pickle
from pathlib import Path

import numpy as np

from .. import stats
from ..diagnostics import FAILURE_TYPES, classify_episode
from ..outcome import near_answerable
from ..rollout import rollout
from ..seeding import derive_seed

POLICIES = ("base", "best_fixed", "diagnosis")
FIELDS = ["run_id", "order", "start_id", "task_id", "question", "policy", "rep",
          "success", "failure_type", "pose_error_mm", "notes"]


def make_sheet(ctx, n_starts: int, reps: int, path: Path) -> list[dict]:
    rng = np.random.default_rng(derive_seed("robot-sheet", ctx.seed))
    tasks = ctx.test_tasks
    pick = rng.choice(len(tasks), size=min(n_starts, len(tasks)), replace=False)
    rows, order = [], 0
    for si, ti in enumerate(pick):
        task = tasks[int(ti)]
        for rep in range(reps):
            for pol in rng.permutation(POLICIES):
                rows.append({"run_id": f"r{order:04d}", "order": order, "start_id": f"start{si:02d}",
                             "task_id": task.task_id, "question": task.question, "policy": str(pol), "rep": rep,
                             "success": "", "failure_type": "", "pose_error_mm": "", "notes": ""})
                order += 1
    write_sheet(rows, path)
    return rows


def write_sheet(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def read_sheet(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def simulate_sheet(ctx, rows: list[dict], policies: dict, shift: dict) -> list[dict]:
    """Fill a sheet with a domain-shifted copy of the toy world (no hardware)."""
    from ..env.toy import ToyEvidenceWorld

    env_cfg = dict(ctx.cfg.get("env", {}))
    env_cfg["obs_noise"] = env_cfg.get("obs_noise", 0.25) * float(shift.get("obs_noise_mult", 2.0))
    env_cfg["action_noise"] = tuple(shift.get("action_noise", (0.03, 4.0)))
    env = ToyEvidenceWorld(seed=ctx.seed, **env_cfg)
    by_id = {t.task_id: t for t in env.tasks("test")}
    learner = ctx.learner
    for row in rows:
        task = by_id[row["task_id"]]
        learner.restore(policies[row["policy"]])
        seed = derive_seed("robot-run", row["start_id"], row["rep"])  # same per start/rep for all policies
        ep = rollout(env, learner, task, task.start_pose, np.random.default_rng(seed), noise_seed=seed, keep_obs=False)
        ok = near_answerable(env, task, ep.final_pose, ctx.spec)
        row["success"] = int(ok)
        row["failure_type"] = "" if ok else classify_episode(env, task, ep, ctx.spec, ctx.lost_k, ctx.vis_thr)
        row["pose_error_mm"] = round(1000 * shift.get("action_noise", (0.03, 4.0))[0], 1)
    return rows


def analyze_sheet(rows: list[dict], sim_means: dict, sim_profiles: dict, analysis: dict) -> dict:
    alpha = float(analysis["alpha"])
    done = [r for r in rows if str(r["success"]).strip() != ""]
    starts = sorted({r["start_id"] for r in done})
    mean = {p: {} for p in POLICIES}
    for s in starts:
        for p in POLICIES:
            vals = [int(r["success"]) for r in done if r["start_id"] == s and r["policy"] == p]
            if vals:
                mean[p][s] = float(np.mean(vals))
    pairs = []
    for a, b in (("diagnosis", "best_fixed"), ("diagnosis", "base"), ("best_fixed", "base")):
        common = [s for s in starts if s in mean[a] and s in mean[b]]
        d = np.array([mean[a][s] - mean[b][s] for s in common])
        if len(d) == 0:
            continue
        ci = stats.mean_ci(d, n_boot=int(analysis.get("n_boot", 2000)))
        sim_d = sim_means.get(a, np.nan) - sim_means.get(b, np.nan)
        reversed_sig = bool(sim_d > 0 and ci[1] < 0) or bool(sim_d < 0 and ci[0] > 0)
        pairs.append({"a": a, "b": b, "n_starts": len(d), "real_diff": float(d.mean()), "ci95": ci,
                      "p_two_sided": stats.signflip_pvalue(d, "two-sided"), "sim_diff": float(sim_d),
                      "same_sign": bool(np.sign(d.mean()) == np.sign(sim_d)), "significant_reversal": reversed_sig})
    failure_tv = {}
    for p in POLICIES:
        fails = [r["failure_type"] for r in done if r["policy"] == p and str(r["success"]) == "0" and r["failure_type"]]
        if fails and p in sim_profiles:
            real = {k: fails.count(k) / len(fails) for k in FAILURE_TYPES}
            sp = sim_profiles[p]["profile"]
            tot = sum(sp.values())
            sim = {k: (sp[k] / tot if tot else 0.0) for k in FAILURE_TYPES}
            failure_tv[p] = {"real": real, "sim": sim, "total_variation": stats.total_variation(real, sim)}
    if any(x["significant_reversal"] for x in pairs):
        h4 = "falsified"
    elif pairs and all(x["same_sign"] for x in pairs):
        h4 = "supported_direction"  # ordering preserved; strength judged by the CIs
    else:
        h4 = "inconclusive"
    return {"n_runs": len(done), "n_starts": len(starts), "pairs": pairs, "failure_types": failure_tv,
            "H4": {"decision": h4, "alpha": alpha}}


def run(ctx) -> dict:
    c3, analysis = ctx.cfg.get("study3", {}), ctx.cfg["analysis"]
    pol_path = ctx.study_dir("study2") / "robot_policies.pkl"
    s2 = ctx.load_json("study2/results.json")
    if not pol_path.exists() or s2 is None:
        raise FileNotFoundError("Study 3 needs Study 2 outputs (robot_policies.pkl, results.json)")
    with open(pol_path, "rb") as fh:
        robot = pickle.load(fh)
    sheet = ctx.study_dir("study3") / "robot_run_sheet.csv"
    rows = make_sheet(ctx, int(c3.get("n_starts", 12)), int(c3.get("reps", 2)), sheet)
    filled_path = Path(c3["filled_sheet"]) if c3.get("filled_sheet") else None
    if filled_path is not None and filled_path.exists():
        rows, source = read_sheet(filled_path), "robot"
    elif ctx.backend == "toy" and c3.get("simulate", True):
        rows = simulate_sheet(ctx, rows, {p: robot[p] for p in POLICIES}, c3.get("shift", {}))
        write_sheet(rows, ctx.study_dir("study3") / "simulated_robot_sheet.csv")
        source = "simulated_domain_shift"
    else:
        out = {"status": "awaiting_robot_runs", "sheet": str(sheet)}
        ctx.save_json("study3/results.json", out)
        return out
    sim_means = {"base": s2["summary"]["base"]["mean_V"],
                 "best_fixed": s2["summary"]["best_fixed"]["mean_V"],
                 "diagnosis": s2["summary"]["diagnosis"]["mean_V"]}
    res = analyze_sheet(rows, sim_means, robot["sim_profiles"], analysis)
    res.update(source=source, sheet=str(sheet), robot_seed=robot["seed"])
    ctx.save_json("study3/results.json", res)
    return res
