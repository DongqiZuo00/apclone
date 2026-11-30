"""Study 2: equal-budget closed loop (H3), with the headroom gate.

Every arm starts from the same initial clone of each seed, sees the same
per-round diagnosis and uses the same per-round training seed. Only the
lesson choice differs. Final evaluation is on the sealed test probes.
"""

from __future__ import annotations

import pickle

import numpy as np

from .. import stats
from ..branching import run_branch
from ..diagnostics import FAILURE_TYPES
from ..evaluation import evaluate
from ..lessons import make_lesson
from ..seeding import derive_seed
from ..snapshots import pretrain
from ..teachers import CycleTeacher, DiagnosisTeacher, FixedTeacher, LPBanditTeacher


def make_teacher(arm: str, lessons: list[str], mode_to_lesson: dict, best_fixed: str):
    if arm == "diagnosis":
        return DiagnosisTeacher(mode_to_lesson, default=best_fixed)
    if arm == "best_fixed":
        return FixedTeacher(best_fixed, name="best_fixed")
    if arm == "uniform":
        return CycleTeacher(lessons)
    if arm == "L0_only":
        return FixedTeacher("L0", name="L0_only")
    if arm == "lp_bandit":
        return LPBanditTeacher(lessons)
    raise ValueError(f"unknown arm {arm!r}")


def run_arm(ctx, teacher, init_state, seed: int, rounds: int, final_probes) -> dict:
    learner = ctx.learner
    learner.restore(init_state)
    trng = np.random.default_rng(derive_seed("teacher", seed, teacher.name))
    diag = ctx.diagnose(learner)
    diag_renders = diag["renders"]
    log = []
    for r in range(rounds):
        lesson = teacher.choose(diag, r, trng)
        usage = make_lesson(lesson).apply(learner, ctx.env, ctx.labeler, ctx.lesson_tasks, ctx.budget,
                                          np.random.default_rng(derive_seed("s2train", seed, r)), ctx.label_temperature)
        new = ctx.diagnose(learner)
        diag_renders += new["renders"]
        teacher.feedback(lesson, diag, new)
        log.append({"round": r, "mode_before": diag["mode"], "profile_before": diag["profile"],
                    "lesson": lesson, "usage": usage.to_dict(), "success_after": new["success_rate"]})
        diag = new
    res = evaluate(learner, ctx.env, final_probes, ctx.tasks_by_id, ctx.spec)
    return {"arm": teacher.name, "seed": seed, "rounds": log, "V_final": res.V,
            "outcomes": res.outcomes.astype(int).tolist(), "diagnosis_renders": diag_renders,
            "_state": learner.snapshot()}


def oracle_greedy(ctx, init_state, seed: int, rounds: int, lessons: list[str], probes) -> dict:
    """Upper bound: branch every lesson each round, keep the best on ``probes``."""
    state, choices, extra_units, V = init_state, [], 0, float("nan")
    for r in range(rounds):
        best = None
        for l in lessons:
            row = run_branch(ctx, state, l, derive_seed("s2train", seed, r), probes, keep_state=True)
            extra_units += row["usage"]["units"]
            if best is None or row["V"] > best["V"]:
                best = row
        state, V = best["_state"], best["V"]
        choices.append(best["lesson"])
    return {"seed": seed, "choices": choices, "V_final": V, "units_all_branches": extra_units}


def initial_states(ctx, n_seeds: int) -> list:
    units = int(ctx.cfg["study2"]["init_units"])
    out = []
    for s in range(n_seeds):
        learner = ctx.new_learner(init_seed=derive_seed("s2init", s))
        out.append(pretrain(ctx, learner, 1000 + s, 0, {}, [units])[0]["state"])
    return out


def run(ctx) -> dict:
    ctx.set_log("study2")
    c2, analysis = ctx.cfg["study2"], ctx.cfg["analysis"]
    alpha, delta = float(analysis["alpha"]), float(analysis["delta_min"])
    s1 = ctx.load_json("study1/results.json") or {}
    lessons = list(s1.get("lessons", c2.get("lessons", ["L0", "L1", "L2", "L3"])))
    mode_to_lesson = s1.get("best_by_mode", c2.get("mode_to_lesson", {}))
    best_fixed = s1.get("best_overall", c2.get("best_fixed", "L0"))
    rounds, n_seeds = int(c2["rounds"]), int(c2["seeds"])
    init = initial_states(ctx, n_seeds)

    # ---- headroom gate on validation probes
    hr = []
    for s in range(min(int(c2.get("oracle_seeds", 2)), n_seeds)):
        orc = oracle_greedy(ctx, init[s], s, rounds, lessons, ctx.probes["eval"])
        fixed = run_arm(ctx, FixedTeacher(best_fixed, name="best_fixed"), init[s], s, rounds, ctx.probes["eval"])
        hr.append({"seed": s, "oracle_V": orc["V_final"], "best_fixed_V": fixed["V_final"],
                   "gap": orc["V_final"] - fixed["V_final"], "oracle_choices": orc["choices"]})
    headroom = float(np.mean([h["gap"] for h in hr])) if hr else float("nan")
    gate = "pass" if headroom >= delta else "fail"
    run_h3 = gate == "pass" or bool(c2.get("force", False))

    # ---- arms on sealed test probes
    arms = list(c2.get("arms", ["diagnosis", "best_fixed", "uniform", "L0_only", "lp_bandit"]))
    results_by_arm: dict = {a: [] for a in arms}
    states: dict = {}
    for s in range(n_seeds):
        for arm in arms:
            out = run_arm(ctx, make_teacher(arm, lessons, mode_to_lesson, best_fixed), init[s], s, rounds,
                          ctx.probes["test"])
            states[(arm, s)] = out.pop("_state")
            ctx.log({"study": "study2", **out})
            results_by_arm[arm].append(out)
    ctx.learner.restore(init[0])
    base_V = []
    for s in range(n_seeds):
        ctx.learner.restore(init[s])
        base_V.append(evaluate(ctx.learner, ctx.env, ctx.probes["test"], ctx.tasks_by_id, ctx.spec).V)

    summary = {a: {"mean_V": float(np.mean([r["V_final"] for r in rs])), "V": [r["V_final"] for r in rs]}
               for a, rs in results_by_arm.items()}
    summary["base"] = {"mean_V": float(np.mean(base_V)), "V": base_V}

    comparisons = []
    if "diagnosis" in results_by_arm:
        for other in ("best_fixed", "lp_bandit"):
            if other not in results_by_arm:
                continue
            d = np.array([a["V_final"] - b["V_final"] for a, b in zip(results_by_arm["diagnosis"], results_by_arm[other])])
            comparisons.append({"vs": other, "mean_diff": float(d.mean()), "n": len(d),
                                "ci95": stats.mean_ci(d, n_boot=int(analysis.get("n_boot", 2000)), seed=ctx.seed),
                                "p_greater": stats.signflip_pvalue(d, "greater")})
        adj = stats.holm([c["p_greater"] for c in comparisons])
        for c, p in zip(comparisons, adj):
            c["p_holm"] = p
            if p < alpha:
                c["decision"] = "superior"
            elif c["ci95"][1] < delta:
                c["decision"] = "not_superior"
            else:
                c["decision"] = "inconclusive"
    if not run_h3:
        h3 = "not_tested_no_headroom"
    elif comparisons and all(c["decision"] == "superior" for c in comparisons):
        h3 = "supported"
    elif comparisons and all(c["decision"] == "not_superior" for c in comparisons):
        h3 = "falsified"
    else:
        h3 = "inconclusive"

    # ---- do diagnosis-arm states stay inside the Study 1 coverage?
    cov = s1.get("profile_coverage")
    outside, total = 0, 0
    if cov:
        for r in results_by_arm.get("diagnosis", []):
            for rd in r["rounds"]:
                total += 1
                outside += any(not (cov[k][0] <= rd["profile_before"][k] <= cov[k][1]) for k in FAILURE_TYPES)

    # ---- policies for the robot study: the median seed of the diagnosis arm
    robot = None
    if "diagnosis" in results_by_arm and "best_fixed" in results_by_arm:
        vs = [r["V_final"] for r in results_by_arm["diagnosis"]]
        med = int(np.argsort(vs)[len(vs) // 2])
        robot = {"seed": med, "base": init[med], "best_fixed": states[("best_fixed", med)],
                 "diagnosis": states[("diagnosis", med)]}
        sim_profiles = {}
        for name in ("base", "best_fixed", "diagnosis"):
            ctx.learner.restore(robot[name])
            sim_profiles[name] = ctx.diagnose(ctx.learner, "test")
        robot["sim_profiles"] = sim_profiles
        with open(ctx.study_dir("study2") / "robot_policies.pkl", "wb") as fh:
            pickle.dump(robot, fh)

    results = {
        "lessons": lessons, "mode_to_lesson": mode_to_lesson, "best_fixed": best_fixed,
        "headroom": {"gap_mean": headroom, "per_seed": hr, "gate": gate},
        "summary": summary, "comparisons": comparisons,
        "H3": {"decision": h3},
        "coverage_check": {"rounds_outside_study1_range": outside, "rounds_total": total},
        "robot_seed": None if robot is None else robot["seed"],
        "sim_profiles": None if robot is None else robot["sim_profiles"],
        "arms_detail": {a: [{k: v for k, v in r.items() if k != "outcomes"} for r in rs] for a, rs in results_by_arm.items()},
    }
    ctx.save_json("study2/results.json", results)
    return results
