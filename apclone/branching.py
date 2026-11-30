"""Counterfactual branching: one parent state, several lessons, paired outcomes.

For a given (snapshot, replicate), every lesson branch starts from the same
restored state and uses the same training seed, and all branches are
evaluated on the same probes. Differences between branches are therefore
caused by the lesson (plus noise that the A/A test measures).
"""

from __future__ import annotations

import time

import numpy as np

from .evaluation import evaluate
from .lessons import make_lesson
from .seeding import derive_seed


def run_branch(ctx, parent_state, lesson_name: str, train_seed: int, probes, keep_state: bool = False) -> dict:
    learner = ctx.learner
    learner.restore(parent_state)
    rng = np.random.default_rng(train_seed)
    t0 = time.perf_counter()
    usage = make_lesson(lesson_name).apply(
        learner, ctx.env, ctx.labeler, ctx.lesson_tasks, ctx.budget, rng, ctx.label_temperature
    )
    t1 = time.perf_counter()
    res = evaluate(learner, ctx.env, probes, ctx.tasks_by_id, ctx.spec)
    t2 = time.perf_counter()
    row = {
        "lesson": lesson_name,
        "train_seed": int(train_seed),
        "usage": usage.to_dict(),
        "outcomes": res.outcomes.astype(int).tolist(),
        "V": res.V,
        "seconds_train": t1 - t0,
        "seconds_eval": t2 - t1,
    }
    if keep_state:
        row["_state"] = learner.snapshot()
    return row


def branch_snapshot(ctx, snap: dict, lessons: list[str], reps: int, probes, study: str,
                    seed_label: str = "branch") -> list[dict]:
    """Branch one snapshot into every lesson, ``reps`` times. Logged to JSONL."""
    rows = []
    for rep in range(reps):
        train_seed = derive_seed(seed_label, snap["snapshot_id"], rep)  # shared by all lessons (CRN)
        for lesson in lessons:
            row = run_branch(ctx, snap["state"], lesson, train_seed, probes)
            row.update(
                study=study,
                snapshot_id=snap["snapshot_id"],
                cluster=snap["cluster"],
                mode=snap.get("mode"),
                rep=rep,
                pre_success=snap["diag"]["success_rate"],
                pre_profile=snap["diag"]["profile"],
            )
            ctx.log(row)
            rows.append(row)
    return rows
