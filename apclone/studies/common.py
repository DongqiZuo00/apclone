"""Experiment context: backend, splits, probe sets, logging and caching."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np

from ..diagnostics import diagnose
from ..lessons import Budget
from ..outcome import OutcomeSpec
from ..seeding import derive_seed


def _jsonable(o):
    if hasattr(o, "tolist"):
        return o.tolist()
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    return str(o)


def dump_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=_jsonable, ensure_ascii=False), encoding="utf-8")


def load_config(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


class Context:
    """Everything a study needs. Splits are by scene:

    * train scenes -> lesson tasks (practice) and teaching tasks (diagnosis probes),
      disjoint by task;
    * val scenes   -> evaluation probes for Study 0/1 and selection in Study 2;
    * test scenes  -> sealed probes, touched only by Study 2's final evaluation.
    """

    def __init__(self, cfg: dict, out_dir: str | Path) -> None:
        self.cfg = cfg
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.seed = int(cfg.get("seed", 0))
        self.backend = cfg.get("backend", "toy")
        if self.backend == "toy":
            from ..env.toy import ToyEvidenceWorld
            from ..labeler import ToyLabeler

            self.env = ToyEvidenceWorld(seed=self.seed, **cfg.get("env", {}))
            self.labeler = ToyLabeler(region=self.env.answer_region, **cfg.get("labeler", {}))
        elif self.backend == "e3vs":  # pragma: no cover - needs the GPU stack
            from ..env.e3vs import E3VSEnv
            from ..labeler import VLMAnswerabilityLabeler

            self.env = E3VSEnv(**cfg["env"])
            self.labeler = VLMAnswerabilityLabeler(**cfg["labeler"])
        else:
            raise ValueError(f"unknown backend {self.backend!r}")

        self.spec = OutcomeSpec(**cfg.get("outcome", {}))
        self.budget = Budget(**cfg.get("budget", {}))
        self.label_temperature = float(cfg.get("label_temperature", 0.03))
        dcfg = cfg.get("diagnostics", {})
        self.lost_k = int(dcfg.get("lost_k", 3))
        self.vis_thr = float(dcfg.get("vis_thr", 0.05))

        train = self.env.tasks("train")
        order = np.random.default_rng(derive_seed("split", self.seed)).permutation(len(train))
        train = [train[i] for i in order]
        n_teach = max(1, int(round(cfg.get("splits", {}).get("teaching_frac", 0.3) * len(train))))
        self.teaching_tasks = train[:n_teach]
        self.lesson_tasks = train[n_teach:]
        self.val_tasks = self.env.tasks("val")
        self.test_tasks = self.env.tasks("test")
        self.tasks_by_id = {t.task_id: t for t in train + self.val_tasks + self.test_tasks}

        from ..evaluation import make_probes

        pc = cfg.get("probes", {})
        self.probes = {
            "teaching": make_probes(self.teaching_tasks, int(pc.get("teaching", 40)), derive_seed("teach", self.seed)),
            "eval": make_probes(self.val_tasks, int(pc.get("eval", 80)), derive_seed("eval", self.seed)),
            "test": make_probes(self.test_tasks, int(pc.get("test", 80)), derive_seed("test", self.seed)),
        }
        self.learner = self._build_learner(derive_seed("ctx-learner", self.seed))
        self._log_path: Path | None = None

    # -------------------------------------------------------------- learners
    def _build_learner(self, init_seed: int):
        lcfg = dict(self.cfg.get("learner", {}))
        if self.backend == "toy":
            from ..policy.linear import LinearLearner

            return LinearLearner(moves=self.env.moves, n_features=self.env.n_features, init_seed=init_seed, **lcfg)
        from ..policy.vlm import VLMLoRALearner  # pragma: no cover

        return VLMLoRALearner(moves=self.env.moves, init_seed=init_seed, **lcfg)

    def new_learner(self, init_seed: int):
        """A freshly initialised learner. Large models re-initialise the shared
        instance instead of loading a second copy."""
        if self.backend == "toy":
            return self._build_learner(init_seed)
        self.learner.reinitialize(init_seed)  # pragma: no cover
        return self.learner  # pragma: no cover

    def diagnose(self, learner=None, probes_key: str = "teaching") -> dict:
        learner = self.learner if learner is None else learner
        return diagnose(learner, self.env, self.probes[probes_key], self.tasks_by_id, self.spec,
                        self.lost_k, self.vis_thr).to_dict()

    # --------------------------------------------------------------- logging
    def study_dir(self, name: str) -> Path:
        d = self.out / name
        d.mkdir(parents=True, exist_ok=True)
        return d

    def set_log(self, study: str) -> None:
        self._log_path = self.study_dir(study) / "branches.jsonl"

    def log(self, row: dict) -> None:
        if self._log_path is None:
            return
        clean = {k: v for k, v in row.items() if not k.startswith("_")}
        with open(self._log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(clean, default=_jsonable) + "\n")

    def save_json(self, rel: str, obj) -> Path:
        path = self.out / rel
        dump_json(path, obj)
        return path

    def load_json(self, rel: str):
        path = self.out / rel
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    def save_cache(self, rel: str, obj) -> None:
        path = self.out / "cache" / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as fh:
            pickle.dump(obj, fh)

    def load_cache(self, rel: str):
        path = self.out / "cache" / rel
        if not path.exists():
            return None
        with open(path, "rb") as fh:
            return pickle.load(fh)
