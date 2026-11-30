"""Shared analysis helpers: per-snapshot summaries, H1 contrasts, H2 regret."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from .. import stats


def per_snapshot(rows: list[dict]) -> list[dict]:
    """Collapse branch rows to one record per snapshot: mean V per lesson over reps."""
    acc: dict[str, dict] = {}
    for r in rows:
        s = acc.setdefault(
            r["snapshot_id"],
            {"snapshot_id": r["snapshot_id"], "cluster": r["cluster"], "mode": r["mode"],
             "pre_success": r["pre_success"], "pre_profile": r["pre_profile"], "Y": defaultdict(list)},
        )
        s["Y"][r["lesson"]].append(r["V"])
    out = []
    for s in acc.values():
        s["Y"] = {k: float(np.mean(v)) for k, v in s["Y"].items()}
        out.append(s)
    return out


def contrast(snaps: list[dict], a: str, b: str, m1: str, m2: str, analysis: dict, seed: int = 0) -> dict:
    """Interaction tau_ab(m1) - tau_ab(m2) with a crossover test.

    crossover: intersection-union test of tau_ab(m1) > 0 AND tau_ab(m2) < 0;
    equivalence: TOST on the interaction with margin delta_min.
    """
    delta, n_boot = float(analysis["delta_min"]), int(analysis.get("n_boot", 2000))
    g1 = [s for s in snaps if s["mode"] == m1 and a in s["Y"] and b in s["Y"]]
    g2 = [s for s in snaps if s["mode"] == m2 and a in s["Y"] and b in s["Y"]]
    res = {"a": a, "b": b, "m1": m1, "m2": m2, "n1": len(g1), "n2": len(g2)}
    if len(g1) < 2 or len(g2) < 2:
        res["status"] = "insufficient"
        return res
    d1 = np.array([s["Y"][a] - s["Y"][b] for s in g1])
    d2 = np.array([s["Y"][a] - s["Y"][b] for s in g2])
    c1 = [s["cluster"] for s in g1]
    c2 = [s["cluster"] for s in g2]
    res.update(
        tau_m1=float(d1.mean()),
        tau_m2=float(d2.mean()),
        interaction=float(d1.mean() - d2.mean()),
        ci95=stats.diff_ci(d1, c1, d2, c2, alpha=0.05, n_boot=n_boot, seed=seed),
        ci90=stats.diff_ci(d1, c1, d2, c2, alpha=0.10, n_boot=n_boot, seed=seed + 1),
        p_interaction=stats.permutation_diff_pvalue(d1, d2, "two-sided", n_perm=int(analysis.get("n_perm", 5000)), seed=seed),
        p_m1_positive=stats.signflip_pvalue(d1, "greater"),
        p_m2_negative=stats.signflip_pvalue(d2, "less"),
        sd_d=float(np.concatenate([d1 - d1.mean(), d2 - d2.mean()]).std(ddof=1)) if len(d1) + len(d2) > 2 else float("nan"),
    )
    res["p_crossover"] = max(res["p_m1_positive"], res["p_m2_negative"])
    res["equivalent"] = stats.tost_equivalent(res["ci90"][0], res["ci90"][1], delta)
    res["status"] = "computed"
    return res


def decide_contrasts(results: list[dict], alpha: float) -> list[dict]:
    computed = [r for r in results if r["status"] == "computed"]
    adj = stats.holm([r["p_crossover"] for r in computed])
    for r, p in zip(computed, adj):
        r["p_crossover_holm"] = p
        if p < alpha:
            r["decision"] = "crossover"
        elif r["equivalent"]:
            r["decision"] = "equivalent"
        else:
            r["decision"] = "inconclusive"
    for r in results:
        r.setdefault("decision", "insufficient")
    return results


def best_lessons(snaps: list[dict], lessons: list[str]) -> tuple[dict, str, dict]:
    """Mean Y per (mode, lesson); best lesson per mode; best lesson overall."""
    table: dict = {}
    for mode in sorted({s["mode"] for s in snaps if s["mode"]}):
        group = [s for s in snaps if s["mode"] == mode]
        table[mode] = {l: float(np.mean([s["Y"][l] for s in group if l in s["Y"]])) for l in lessons}
    overall = {l: float(np.mean([s["Y"][l] for s in snaps if l in s["Y"]])) for l in lessons}
    best_by_mode = {m: max(row, key=row.get) for m, row in table.items()}
    best_overall = max(overall, key=overall.get)
    table["_overall"] = overall
    return table, best_overall, best_by_mode


def h2_regret(snaps: list[dict], lessons: list[str], analysis: dict, seed: int = 0) -> dict:
    """Leave-one-cluster-out: diagnosis rule vs success-rate rule, regret vs per-snapshot best."""
    clusters = sorted({s["cluster"] for s in snaps})
    if len(clusters) < 2:
        return {"status": "insufficient", "reason": "need >= 2 training-seed clusters"}
    imp, clus, reg_d, reg_s = [], [], [], []
    for c in clusters:
        train = [s for s in snaps if s["cluster"] != c]
        test = [s for s in snaps if s["cluster"] == c]
        if not train or not test:
            continue
        _, glob, by_mode = best_lessons(train, lessons)
        cuts = np.quantile([s["pre_success"] for s in train], [1 / 3, 2 / 3])

        def sr_bin(x):
            return int(np.searchsorted(cuts, x, side="right"))

        by_bin = {}
        for b in range(3):
            grp = [s for s in train if sr_bin(s["pre_success"]) == b]
            if grp:
                means = {l: np.mean([s["Y"][l] for s in grp]) for l in lessons}
                by_bin[b] = max(means, key=means.get)
        for s in test:
            oracle = max(s["Y"][l] for l in lessons)
            rd = oracle - s["Y"][by_mode.get(s["mode"], glob)]
            rs = oracle - s["Y"][by_bin.get(sr_bin(s["pre_success"]), glob)]
            reg_d.append(rd)
            reg_s.append(rs)
            imp.append(rs - rd)
            clus.append(c)
    imp = np.array(imp)
    delta, alpha = float(analysis["delta_min"]), float(analysis["alpha"])
    ci = stats.mean_ci(imp, clus, n_boot=int(analysis.get("n_boot", 2000)), seed=seed)
    p = stats.signflip_pvalue(imp, "greater")
    if p < alpha and ci[0] > 0:
        decision = "supported"
    elif ci[1] < delta / 2:
        decision = "falsified"
    else:
        decision = "inconclusive"
    return {
        "status": "computed",
        "n": int(len(imp)),
        "regret_diagnosis": float(np.mean(reg_d)),
        "regret_success_rate": float(np.mean(reg_s)),
        "improvement": float(imp.mean()),
        "ci95": ci,
        "p_greater": p,
        "decision": decision,
    }
