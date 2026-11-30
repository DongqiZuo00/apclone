"""VLM + LoRA learner for E3VS-Bench.

STATUS: UNVERIFIED SCAFFOLD. It implements the Learner contract with Hugging
Face ``transformers`` + ``peft`` but has not been run here (no GPU). Expect
to adapt the chat template and the processor call to the chosen backbone.

Design:
* Actions are offered as lettered options; the policy is the next-token
  distribution over those letters (one forward pass per step).
* Move labels and the stop label are combined into one target distribution
  over letters; stop-only examples use a binary loss on the stop letter.
* ``snapshot()`` keeps only LoRA weights, optimiser state and RNG state on
  CPU, so branching an 8B model costs megabytes, not a model copy.
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np

from .base import LabeledData, Learner


class VLMLoRALearner(Learner):  # pragma: no cover - needs a GPU stack
    LETTERS = "ABCDEFGHIJKLMNOP"

    def __init__(
        self,
        model_name: str,
        moves: list[str],
        lora_r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.0,
        target_modules: list[str] | None = None,
        lr: float = 1e-4,
        stop_weight: float = 1.0,
        batch_size: int = 4,
        device: str = "cuda",
        dtype: str = "bfloat16",
        init_seed: int = 0,
    ) -> None:
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForImageTextToText, AutoProcessor

        torch.manual_seed(init_seed)
        self.torch = torch
        self.moves = list(moves)
        self.options = self.moves + ["stop"]
        self.device = device
        self.stop_weight = float(stop_weight)
        self.batch_size = int(batch_size)
        self.processor = AutoProcessor.from_pretrained(model_name)
        base = AutoModelForImageTextToText.from_pretrained(model_name, torch_dtype=getattr(torch, dtype)).to(device)
        cfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=target_modules or ["q_proj", "k_proj", "v_proj", "o_proj"],
        )
        self.model = get_peft_model(base, cfg)
        self.optimizer = torch.optim.AdamW([p for p in self.model.parameters() if p.requires_grad], lr=lr)
        tok = self.processor.tokenizer
        self.letter_ids = [tok.encode(self.LETTERS[i], add_special_tokens=False)[0] for i in range(len(self.options))]

    # --------------------------------------------------------------- prompt
    def _inputs(self, image: Any, question: str):
        lines = [f"{self.LETTERS[i]}. {a}" for i, a in enumerate(self.options)]
        text = (
            f"Question: {question}\nMove the camera until the answer is visible, then stop.\n"
            + "\n".join(lines)
            + "\nAnswer with a single letter."
        )
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]
        prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True)
        return self.processor(text=[prompt], images=[image], return_tensors="pt").to(self.device)

    def _letter_logits(self, image: Any, question: str):
        out = self.model(**self._inputs(image, question))
        return out.logits[0, -1, self.letter_ids].float()

    # --------------------------------------------------------------- policy
    def act(self, obs: dict, rng: np.random.Generator) -> str:
        u = float(rng.random(2)[1])  # two draws per step, like the toy learner
        with self.torch.no_grad():
            p = self.torch.softmax(self._letter_logits(obs["image"], obs["question"]), -1).cpu().numpy()
        cdf = np.cumsum(p)
        idx = int(min(np.searchsorted(cdf, u * cdf[-1]), len(self.options) - 1))
        return self.options[idx]

    def featurize(self, obs: dict) -> Any:
        return (obs["image"], obs["question"])

    def fit(self, data: LabeledData, grad_steps: int, rng: np.random.Generator) -> dict:
        torch = self.torch
        n = len(data)
        if n == 0 or grad_steps <= 0:
            return {"n": n}
        self.model.train()
        last = None
        for _ in range(int(grad_steps)):
            idx = rng.integers(0, n, size=min(self.batch_size, n))
            self.optimizer.zero_grad()
            total = 0.0
            for i in idx:
                image, question = data.x[i]
                logp = torch.log_softmax(self._letter_logits(image, question), -1)
                ym, ys = data.y_move[i], data.y_stop[i]
                if ym is not None and ys is not None:
                    target = np.concatenate([(1.0 - ys) * np.asarray(ym), [ys]])
                    loss = -(torch.tensor(target, device=logp.device, dtype=logp.dtype) * logp).sum()
                elif ys is not None:
                    p_stop = logp[-1].exp().clamp(1e-6, 1 - 1e-6)
                    loss = -self.stop_weight * (ys * p_stop.log() + (1 - ys) * (1 - p_stop).log())
                else:
                    target = np.asarray(ym)
                    loss = -(torch.tensor(target, device=logp.device, dtype=logp.dtype) * logp[:-1]).sum()
                (loss / len(idx)).backward()
                total += float(loss)
            self.optimizer.step()
            last = total / len(idx)
        self.model.eval()
        return {"n": n, "loss": last}

    # ------------------------------------------------------- state handling
    def reinitialize(self, init_seed: int) -> None:
        """Fresh LoRA weights and optimiser on the already-loaded base model."""
        torch = self.torch
        torch.manual_seed(init_seed)
        for module in self.model.modules():
            if hasattr(module, "reset_lora_parameters"):
                module.reset_lora_parameters("default", True)
        lr = self.optimizer.param_groups[0]["lr"]
        self.optimizer = torch.optim.AdamW([p for p in self.model.parameters() if p.requires_grad], lr=lr)

    def snapshot(self) -> dict:
        from peft import get_peft_model_state_dict

        torch = self.torch
        lora = {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(self.model).items()}
        opt = self.optimizer.state_dict()
        opt_cpu = copy.deepcopy(
            {
                "state": {k: {n: (t.detach().cpu().clone() if torch.is_tensor(t) else t) for n, t in v.items()}
                          for k, v in opt["state"].items()},
                "param_groups": opt["param_groups"],
            }
        )
        return {"lora": lora, "optimizer": opt_cpu, "torch_rng": torch.get_rng_state()}

    def restore(self, state: dict) -> None:
        from peft import set_peft_model_state_dict

        set_peft_model_state_dict(self.model, state["lora"])
        self.optimizer.load_state_dict(copy.deepcopy(state["optimizer"]))
        self.torch.set_rng_state(state["torch_rng"])
