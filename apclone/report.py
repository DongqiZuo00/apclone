"""Markdown summary of a run (gates first, then hypotheses)."""

from __future__ import annotations

import math
from pathlib import Path


def _f(x, nd=3):
    if x is None:
        return "-"
    if isinstance(x, (list, tuple)) and len(x) == 2:
        return f"[{_f(x[0], nd)}, {_f(x[1], nd)}]"
    if isinstance(x, float):
        return "nan" if math.isnan(x) else f"{x:.{nd}f}"
    return str(x)


def write_report(out: Path, s0: dict | None, s1: dict | None, s2: dict | None, s3: dict | None, meta: dict) -> Path:
    L = [f"# apclone run report: {meta.get('config', '')}", ""]
    L.append(f"Backend: `{meta.get('backend')}` · seed {meta.get('seed')} · wall time {meta.get('seconds', 0):.1f} s")
    L.append("")
    if s0:
        L += ["## Study 0: measurement instrument", "", "| gate | status |", "| --- | --- |"]
        L += [f"| {k} | {v} |" for k, v in s0["gates"].items()]
        det, aa, pc, nc, pr = s0["determinism"], s0["aa"], s0["positive_control"], s0["negative_control"], s0["proxy"]
        L += ["",
              f"- Branch cost: {_f(det['seconds_per_branch'])} s, {det['units_per_branch']} budget units per branch.",
              f"- Proxy vs ground truth: kappa {_f(pr.get('kappa'))} on {pr.get('n')} frames ({pr['status']}).",
              f"- A/A: sigma_branch {_f(aa['sigma_branch'])}; unit-level false-positive rate {_f(aa['fpr_unit_level'])} "
              f"(min achievable p {_f(aa['min_achievable_p'])}); naive probe-level rate {_f(aa['fpr_probe_level_naive'])}.",
              f"- Positive control (L3 - L2, stop-deficient minus motion-deficient): interaction "
              f"{_f(pc.get('interaction'))}, 95% CI {_f(pc.get('ci95'))}; pre-lesson success {pc.get('pre_success')}.",
              f"- Negative control (L0 - L0p): {_f(nc['mean_diff'])}, 95% CI {_f(nc['ci95'])}.",
              f"- Sample size for Study 1 at sigma_d {_f(s0['power']['sigma_d_used'])}: {s0['power']['n_per_type']} per failure type.",
              ""]
    if s1:
        L += ["## Study 1: effect map (H1, H2)", "",
              f"Selected snapshots per failure type: {s1['selection']}", "",
              "| failure type | " + " | ".join(s1["lessons"]) + " | best |",
              "| --- | " + " | ".join("---" for _ in s1["lessons"]) + " | --- |"]
        for mode, row in s1["mean_Y"].items():
            best = s1["best_by_mode"].get(mode, s1["best_overall"] if mode == "_overall" else "")
            L.append(f"| {mode} | " + " | ".join(_f(row[l]) for l in s1["lessons"]) + f" | {best} |")
        L += ["", f"**H1: {s1['H1']['decision']}**", ""]
        for r in s1["H1"]["primary"]:
            if r["status"] == "computed":
                L.append(f"- {r['a']} vs {r['b']}, {r['m1']} vs {r['m2']} (n={r['n1']}/{r['n2']}): interaction "
                         f"{_f(r['interaction'])}, 95% CI {_f(r['ci95'])}, crossover p (Holm) {_f(r.get('p_crossover_holm'))} "
                         f"-> {r['decision']}")
            else:
                L.append(f"- {r['a']} vs {r['b']}, {r['m1']} vs {r['m2']}: {r['decision']} (n={r['n1']}/{r['n2']})")
        h2 = s1["H2"]
        L += ["", f"**H2: {h2.get('decision', h2.get('status'))}**"]
        if h2.get("status") == "computed":
            L.append(f"- regret with diagnosis {_f(h2['regret_diagnosis'])} vs success-rate rule "
                     f"{_f(h2['regret_success_rate'])}; improvement {_f(h2['improvement'])}, 95% CI {_f(h2['ci95'])}.")
        L += [f"- Observed sigma_d {_f(s1['sigma_d_observed'])}; recommended n per type {s1['n_per_type_recommended']}.", ""]
    if s2:
        hr = s2["headroom"]
        L += ["## Study 2: equal-budget closed loop (H3)", "",
              f"Headroom (oracle greedy minus best fixed `{s2['best_fixed']}`, validation): {_f(hr['gap_mean'])} -> gate {hr['gate']}",
              "", "| arm | mean test success |", "| --- | --- |"]
        L += [f"| {a} | {_f(v['mean_V'])} |" for a, v in s2["summary"].items()]
        L += ["", f"**H3: {s2['H3']['decision']}**"]
        for c in s2["comparisons"]:
            L.append(f"- diagnosis vs {c['vs']}: {_f(c['mean_diff'])}, 95% CI {_f(c['ci95'])}, p (Holm) {_f(c['p_holm'])} -> {c['decision']}")
        cc = s2["coverage_check"]
        L += [f"- Diagnosis-arm rounds outside the Study 1 profile range: {cc['rounds_outside_study1_range']}/{cc['rounds_total']}.", ""]
    if s3:
        L += ["## Study 3: robot protocol (H4)", ""]
        if s3.get("status") == "awaiting_robot_runs":
            L.append(f"Run sheet written to `{s3['sheet']}`; waiting for robot runs.")
        else:
            L.append(f"Source: {s3['source']} · {s3['n_runs']} runs over {s3['n_starts']} starts")
            L.append("")
            for p in s3["pairs"]:
                L.append(f"- {p['a']} vs {p['b']}: real {_f(p['real_diff'])} (95% CI {_f(p['ci95'])}), sim {_f(p['sim_diff'])}")
            L += ["", f"**H4: {s3['H4']['decision']}**"]
        L.append("")
    path = Path(out) / "REPORT.md"
    path.write_text("\n".join(L), encoding="utf-8")
    return path
