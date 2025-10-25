from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from peft import LoraConfig, PeftModel, TaskType, get_peft_model


class TextDataset(Dataset):
    """Tokenize text sequences for causal language modelling."""

    def __init__(self, tokenizer, texts: Sequence[str], block_size: int = 128):
        tokens = tokenizer(
            list(texts),
            truncation=True,
            padding=True,
            max_length=block_size,
            return_tensors="pt",
        )
        self.input_ids = tokens["input_ids"]
        self.attn_mask = tokens["attention_mask"]

    def __len__(self) -> int:
        return self.input_ids.size(0)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        x = self.input_ids[idx]
        m = self.attn_mask[idx]
        return {"input_ids": x, "attention_mask": m, "labels": x}


@dataclass
class AdapterStats:
    steps_trained: int = 0
    last_score: float = 0.0


class LLMAgent:
    """Wrap a causal LM with LoRA adapters and utility helpers for continual learning."""

    def __init__(
        self,
        model_name: str = "distilgpt2",
        lora_cfg: Optional[Dict] = None,
        device: str = "cpu",
        max_length: int = 128,
    ):
        self.device = torch.device(device)
        self.block_size = max_length

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        base_model = AutoModelForCausalLM.from_pretrained(model_name)
        self.lora_cfg = self._build_lora_config(lora_cfg or {})
        self.model: PeftModel = get_peft_model(base_model, self.lora_cfg)

        self.model.to(self.device)
        self.base_adapter = self.model.active_adapter or "default"
        self.active_adapter = self.base_adapter
        self.adapter_stats: Dict[str, AdapterStats] = {
            self.base_adapter: AdapterStats()
        }

    def _build_lora_config(self, cfg: Dict) -> LoraConfig:
        target_modules = cfg.get(
            "target_modules",
            [
                "c_attn",
                "c_proj",
            ],
        )
        return LoraConfig(
            r=cfg.get("r", 8),
            lora_alpha=cfg.get("alpha", 16),
            lora_dropout=cfg.get("dropout", 0.05),
            task_type=TaskType.CAUSAL_LM,
            target_modules=target_modules,
        )

    # ------------------------------------------------------------------ #
    # Adapter management
    # ------------------------------------------------------------------ #
    def ensure_adapter(self, adapter_name: str) -> None:
        if adapter_name not in self.model.peft_config:
            self.model.add_adapter(adapter_name, self.lora_cfg)
            self.adapter_stats[adapter_name] = AdapterStats()
        self.set_adapter(adapter_name)

    def set_adapter(self, adapter_name: str) -> None:
        if adapter_name not in self.model.peft_config:
            raise ValueError(f"Unknown adapter {adapter_name}")
        self.model.set_adapter(adapter_name)
        self.active_adapter = adapter_name

    def delete_adapter(self, adapter_name: str) -> bool:
        if adapter_name == self.base_adapter:
            return False
        if adapter_name in self.model.peft_config:
            self.model.delete_adapter(adapter_name)
            self.adapter_stats.pop(adapter_name, None)
            if self.active_adapter == adapter_name:
                self.set_adapter(self.base_adapter)
            return True
        return False

    def adapters(self) -> List[str]:
        return list(self.model.peft_config.keys())

    # ------------------------------------------------------------------ #
    # Training & evaluation
    # ------------------------------------------------------------------ #
    def train_steps(
        self,
        adapter_name: str,
        new_texts: Sequence[str],
        *,
        steps: int = 200,
        lr: float = 2e-4,
        batch_size: int = 8,
        replay_texts: Optional[Sequence[str]] = None,
        ewc=None,
        gradient_clip: float = 1.0,
    ) -> Tuple[float, float]:
        self.ensure_adapter(adapter_name)

        payload = list(new_texts)
        if replay_texts:
            payload.extend(replay_texts)

        if not payload:
            return 0.0

        dataset = TextDataset(self.tokenizer, payload, block_size=self.block_size)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        optim = torch.optim.AdamW(
            self.model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.0
        )
        sched = get_linear_schedule_with_warmup(
            optim,
            num_warmup_steps=max(1, int(0.1 * steps)),
            num_training_steps=max(steps, 1),
        )

        self.model.train()
        losses: List[float] = []
        penalties: List[float] = []
        data_iter = iter(dataloader)
        for step_idx in range(max(1, steps)):
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(dataloader)
                batch = next(data_iter)

            batch = {k: v.to(self.device) for k, v in batch.items()}
            outputs = self.model(**batch)
            loss = outputs.loss
            if ewc is not None:
                penalty_term = ewc.penalty(self.model)
                penalties.append(float(penalty_term.detach().cpu().item()))
                loss = loss + penalty_term
            loss.backward()
            if gradient_clip:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), gradient_clip)
            optim.step()
            sched.step()
            self.model.zero_grad(set_to_none=True)
            losses.append(loss.item())

        stats = self.adapter_stats.setdefault(adapter_name, AdapterStats())
        stats.steps_trained += steps

        avg_loss = float(sum(losses) / max(len(losses), 1))
        avg_penalty = float(sum(penalties) / max(len(penalties), 1)) if penalties else 0.0
        return avg_loss, avg_penalty

    @torch.no_grad()
    def perplexity(
        self,
        adapter_name: str,
        texts: Sequence[str],
        batch_size: int = 8,
    ) -> float:
        from math import exp

        if not texts:
            return float("nan")

        if adapter_name not in self.model.peft_config:
            raise ValueError(f"Adapter {adapter_name} not initialised")
        self.set_adapter(adapter_name)
        dataset = TextDataset(self.tokenizer, texts, block_size=self.block_size)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

        self.model.eval()
        loss_sum, n_tokens = 0.0, 0
        for batch in dataloader:
            batch = {k: v.to(self.device) for k, v in batch.items()}
            outputs = self.model(**batch)
            loss = outputs.loss
            bs = batch["input_ids"].size(0)
            loss_sum += float(loss.item()) * bs
            n_tokens += bs
        return float(exp(loss_sum / max(n_tokens, 1)))

    @torch.no_grad()
    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        """
        Embed texts using LM hidden states (mean-pooled last layer).
        Better than input embeddings as they capture contextual information.
        """
        if not texts:
            return np.zeros((0, self.embedding_dim), dtype=np.float32)

        tokens = self.tokenizer(
            list(texts),
            truncation=True,
            padding=True,
            max_length=self.block_size,
            return_tensors="pt",
        )
        tokens = {k: v.to(self.device) for k, v in tokens.items()}
        
        # Forward pass with hidden states
        self.model.eval()
        outputs = self.model.base_model(
            **tokens,
            output_hidden_states=True,
        )
        
        # Extract last hidden layer
        last_hidden = outputs.hidden_states[-1]  # (batch, seq_len, hidden_dim)
        
        # Mean pool with attention mask
        mask = tokens["attention_mask"].unsqueeze(-1)  # (batch, seq_len, 1)
        summed = (last_hidden * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1)
        averaged = summed / counts
        
        # Normalize to unit vectors
        normalized = torch.nn.functional.normalize(averaged, dim=-1)
        return normalized.cpu().numpy().astype(np.float32)

    @property
    def embedding_dim(self) -> int:
        """Return hidden dimension for LM hidden state embeddings."""
        return self.model.config.hidden_size

    def parameters_for_ewc(self) -> Dict[str, torch.nn.Parameter]:
        return {n: p for n, p in self.model.named_parameters() if p.requires_grad}

    def has_adapter(self, adapter_name: str) -> bool:
        return adapter_name in self.model.peft_config
