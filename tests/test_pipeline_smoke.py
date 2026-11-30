"""End-to-end: every study runs on a micro config and writes its outputs."""

import json

from apclone.cli import main


def test_all_studies_run(micro_cfg, tmp_path):
    cfg_path = tmp_path / "micro.json"
    cfg_path.write_text(json.dumps(micro_cfg))
    out = tmp_path / "run"
    assert main(["run", "--config", str(cfg_path), "--out", str(out), "--studies", "0,1,2,3"]) == 0
    for s in ("study0", "study1", "study2", "study3"):
        assert (out / s / "results.json").exists(), s
    r0 = json.loads((out / "study0" / "results.json").read_text())
    assert r0["gates"]["determinism"] == "pass"
    assert set(r0["gates"]) == {"determinism", "proxy_kappa", "aa_false_positive_rate", "positive_control", "negative_control"}
    r1 = json.loads((out / "study1" / "results.json").read_text())
    assert r1["H1"]["decision"] in {"supported", "falsified", "inconclusive", "not_testable"}
    r2 = json.loads((out / "study2" / "results.json").read_text())
    assert set(r2["summary"]) >= {"diagnosis", "best_fixed", "lp_bandit", "base"}
    assert (out / "REPORT.md").exists()
    lines = (out / "study1" / "branches.jsonl").read_text().strip().splitlines()
    row = json.loads(lines[0])
    assert {"snapshot_id", "lesson", "train_seed", "usage", "outcomes", "V", "pre_profile"} <= set(row)
