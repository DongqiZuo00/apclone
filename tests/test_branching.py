import numpy as np
import pytest

from apclone.branching import run_branch
from apclone.evaluation import evaluate
from apclone.lessons import Budget, make_lesson


def test_same_seed_same_branch(ctx):
    state = ctx.learner.snapshot()
    r1 = run_branch(ctx, state, "L2", 123, ctx.probes["eval"])
    r2 = run_branch(ctx, state, "L2", 123, ctx.probes["eval"])
    assert r1["outcomes"] == r2["outcomes"]
    assert r1["usage"] == r2["usage"]


def test_branching_never_touches_parent(ctx):
    state = ctx.learner.snapshot()
    W = state["W"].copy()
    for lesson in ("L0", "L1", "L2", "L3"):
        run_branch(ctx, state, lesson, 5, ctx.probes["eval"])
    assert np.array_equal(state["W"], W)
    ctx.learner.restore(state)
    assert np.array_equal(ctx.learner.W, W)


def test_lessons_change_the_learner(ctx):
    state = ctx.learner.snapshot()
    run_branch(ctx, state, "L0", 1, ctx.probes["eval"])
    assert not np.array_equal(ctx.learner.W, state["W"])
    run_branch(ctx, state, "L3", 1, ctx.probes["eval"])
    # L3 supervises the stop head only; with fresh Adam moments the move head stays put
    assert np.array_equal(ctx.learner.W, state["W"])
    assert not np.array_equal(ctx.learner.w_stop, state["w_stop"])


@pytest.mark.parametrize("kind", ["units", "labeled_states"])
def test_equal_budget_across_lessons(ctx, kind):
    amount = 600 if kind == "units" else 40
    budget = Budget(kind=kind, amount=amount, grad_steps=10)
    state = ctx.learner.snapshot()
    used = {}
    for name in ("L0", "L0p", "L1", "L2", "L3"):
        ctx.learner.restore(state)
        u = make_lesson(name).apply(ctx.learner, ctx.env, ctx.labeler, ctx.lesson_tasks, budget,
                                    np.random.default_rng(0))
        used[name] = u
        assert u.grad_steps == 10
        spent = u.units if kind == "units" else u.labeled
        assert spent <= amount
        if kind == "units":
            assert spent >= amount - (ctx.env.max_steps + 1 + 13)
        else:
            assert spent == amount


def test_evaluation_uses_common_random_numbers(ctx):
    state = ctx.learner.snapshot()
    ctx.learner.restore(state)
    a = evaluate(ctx.learner, ctx.env, ctx.probes["eval"], ctx.tasks_by_id, ctx.spec).outcomes
    ctx.learner.restore(state)
    b = evaluate(ctx.learner, ctx.env, ctx.probes["eval"], ctx.tasks_by_id, ctx.spec).outcomes
    assert np.array_equal(a, b)
