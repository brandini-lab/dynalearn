from __future__ import annotations

from typing import Dict, Iterable, Optional

import torch


class EWC:
    """Diagonal Fisher Information Matrix based regulariser."""

    def __init__(self, lambda_: float = 2.0):
        self.lambda_ = lambda_
        self.means: Dict[str, torch.Tensor] = {}
        self.fisher: Dict[str, torch.Tensor] = {}
        self.ready: bool = False
        self._has_reference = False
        self._has_fisher = False
        self._params: Dict[str, torch.nn.Parameter] = {}

    def _named_trainable(self, model: torch.nn.Module) -> Dict[str, torch.nn.Parameter]:
        return {n: p for n, p in model.named_parameters() if p.requires_grad}

    def _update_ready(self) -> None:
        self.ready = self._has_reference and self._has_fisher

    @torch.no_grad()
    def set_reference(self, model: torch.nn.Module) -> None:
        """
        Snapshot current parameters after finishing a task.

        Should be invoked once training on the current task has completed.
        """
        params = self._named_trainable(model)
        self._params = params
        if not params:
            self.means.clear()
            self._has_reference = False
            self._update_ready()
            return

        self.means = {n: p.detach().clone().cpu() for n, p in params.items()}
        self._has_reference = True
        self._update_ready()

    def estimate_fisher(
        self,
        model: torch.nn.Module,
        data_iter: Iterable[Dict[str, torch.Tensor]],
        *,
        device: torch.device,
        max_batches: Optional[int] = None,
    ) -> None:
        params = self._named_trainable(model)
        if not params:
            self.fisher.clear()
            self._has_fisher = False
            self._update_ready()
            return

        fisher_accum = {n: torch.zeros_like(p, device=device) for n, p in params.items()}

        batches_seen = 0
        model.eval()
        for batch in data_iter:
            if max_batches is not None and batches_seen >= max_batches:
                break
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = model(**batch).loss
            loss.backward()
            batches_seen += 1
            for name, param in params.items():
                if param.grad is not None:
                    fisher_accum[name] += param.grad.detach() ** 2
            model.zero_grad(set_to_none=True)

        if batches_seen == 0:
            self.fisher.clear()
            self._has_fisher = False
            self._update_ready()
            return

        self.fisher = {
            name: (tensor / batches_seen).detach().cpu() for name, tensor in fisher_accum.items()
        }
        self._has_fisher = True
        self._update_ready()

    def penalty(self, model: torch.nn.Module) -> torch.Tensor:
        if not self.ready or not self.fisher:
            return torch.zeros(1, device=next(model.parameters()).device, dtype=torch.float32).sum()

        total = torch.zeros(1, device=next(model.parameters()).device, dtype=torch.float32).sum()
        for name, param in self._named_trainable(model).items():
            if not param.requires_grad:
                continue
            if name not in self.means:
                continue
            mean = self.means[name].to(param.device)
            fim = self.fisher.get(name, torch.zeros_like(param)).to(param.device)
            total = total + (fim * (param - mean) ** 2).sum()
        return self.lambda_ * total
