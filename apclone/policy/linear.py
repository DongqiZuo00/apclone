"""A numpy policy for the toy world: softmax move head + logistic stop head,
trained with Adam. Small enough to branch thousands of times on a laptop,
but it has real optimiser state, so clones are true clones."""

from __future__ import annotations

import copy

import numpy as np

from .base import LabeledData, Learner


def _softmax(z: np.ndarray, axis: int = -1) -> np.ndarray:
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


class LinearLearner(Learner):
    def __init__(
        self,
        moves: list[str],
        n_features: int,
        lr: float = 0.05,
        temperature: float = 1.0,
        stop_bias_init: float = -4.0,
        stop_weight: float = 1.0,
        batch_size: int = 64,
        init_scale: float = 0.01,
        init_seed: int = 0,
    ) -> None:
        self.moves = list(moves)
        self.n_features = int(n_features)
        self.lr = float(lr)
        self.temperature = float(temperature)
        self.stop_weight = float(stop_weight)
        self.batch_size = int(batch_size)
        rng = np.random.default_rng(init_seed)
        self.W = rng.normal(0.0, init_scale, size=(len(self.moves), self.n_features))
        self.w_stop = np.zeros(self.n_features)
        self.w_stop[0] = stop_bias_init
        self.W0 = self.W.copy()  # initial weights: reference for constructed deficits
        self.w_stop0 = self.w_stop.copy()
        self._zero_adam()

    def _zero_adam(self) -> None:
        self.adam = {
            "mW": np.zeros_like(self.W),
            "vW": np.zeros_like(self.W),
            "ms": np.zeros_like(self.w_stop),
            "vs": np.zeros_like(self.w_stop),
            "t": 0,
        }

    # --------------------------------------------------------------- policy
    def stop_prob(self, f: np.ndarray) -> float:
        return float(_sigmoid(self.w_stop @ f))

    def move_probs(self, f: np.ndarray) -> np.ndarray:
        return _softmax(self.W @ f / self.temperature)

    def act(self, obs: dict, rng: np.random.Generator) -> str:
        f = obs["features"]
        u_stop, u_move = rng.random(2)  # always two draws: keeps branches aligned
        if u_stop < self.stop_prob(f):
            return "stop"
        cdf = np.cumsum(self.move_probs(f))
        idx = int(min(np.searchsorted(cdf, u_move * cdf[-1]), len(self.moves) - 1))
        return self.moves[idx]

    def featurize(self, obs: dict) -> np.ndarray:
        return np.asarray(obs["features"], dtype=float).copy()

    # ------------------------------------------------------------- training
    def fit(self, data: LabeledData, grad_steps: int, rng: np.random.Generator) -> dict:
        n = len(data)
        if n == 0 or grad_steps <= 0:
            return {"n": n, "loss_move": None, "loss_stop": None}
        X = np.stack(data.x)
        k = len(self.moves)
        has_move = np.array([y is not None for y in data.y_move], dtype=float)
        Ym = np.stack([y if y is not None else np.zeros(k) for y in data.y_move])
        has_stop = np.array([y is not None for y in data.y_stop], dtype=float)
        Ys = np.array([y if y is not None else 0.0 for y in data.y_stop], dtype=float)
        b1, b2, eps = 0.9, 0.999, 1e-8
        lm = ls = 0.0
        for _ in range(int(grad_steps)):
            idx = rng.integers(0, n, size=min(self.batch_size, n))
            x, ym, mm, ys, ms = X[idx], Ym[idx], has_move[idx], Ys[idx], has_stop[idx]
            p = _softmax(x @ self.W.T / self.temperature, axis=1)
            nm = max(mm.sum(), 1.0)
            gW = (((p - ym) * mm[:, None]).T @ x) / (self.temperature * nm)
            q = _sigmoid(x @ self.w_stop)
            ns = max(ms.sum(), 1.0)
            gs = self.stop_weight * (((q - ys) * ms) @ x) / ns
            lm = float(-(mm[:, None] * ym * np.log(p + 1e-12)).sum() / nm)
            ls = float(-(ms * (ys * np.log(q + 1e-12) + (1 - ys) * np.log(1 - q + 1e-12))).sum() / ns)
            a = self.adam
            a["t"] += 1
            t = a["t"]
            for key_m, key_v, g, name in (("mW", "vW", gW, "W"), ("ms", "vs", gs, "w_stop")):
                a[key_m] = b1 * a[key_m] + (1 - b1) * g
                a[key_v] = b2 * a[key_v] + (1 - b2) * g * g
                mhat = a[key_m] / (1 - b1**t)
                vhat = a[key_v] / (1 - b2**t)
                setattr(self, name, getattr(self, name) - self.lr * mhat / (np.sqrt(vhat) + eps))
        return {"n": n, "loss_move": lm, "loss_stop": ls}

    # ------------------------------------------------------- state handling
    def snapshot(self) -> dict:
        return copy.deepcopy(
            {
                "W": self.W,
                "w_stop": self.w_stop,
                "W0": self.W0,
                "w_stop0": self.w_stop0,
                "adam": self.adam,
                "stop_weight": self.stop_weight,
            }
        )

    def restore(self, state: dict) -> None:
        s = copy.deepcopy(state)
        self.W, self.w_stop = s["W"], s["w_stop"]
        self.W0, self.w_stop0 = s["W0"], s["w_stop0"]
        self.adam = s["adam"]
        self.stop_weight = s["stop_weight"]

    # ------------------------------------------- constructed-deficit helpers
    def reset_stop_head(self) -> None:
        """Stop head back to initialisation (a 'never learned to stop' learner)."""
        self.w_stop = self.w_stop0.copy()
        self.adam["ms"] = np.zeros_like(self.w_stop)
        self.adam["vs"] = np.zeros_like(self.w_stop)

    def blend_move_head(self, alpha: float) -> None:
        """Shrink the move head toward initialisation (alpha=1 keeps it)."""
        self.W = self.W0 + float(alpha) * (self.W - self.W0)
        self.adam["mW"] = np.zeros_like(self.W)
        self.adam["vW"] = np.zeros_like(self.W)
