from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import torch
import yaml
from torch.utils.data import DataLoader

from .brain import BasalGanglia, Hippocampus, Neurogenesis, PrefrontalCortex
from .envs.text_tasks import toy_text_tasks
from .envs.stream_text import stream_text_tasks
from .eval.metrics import compute_bwt_fwt
from .learners.ewc import EWC
from .learners.llm_agent import LLMAgent, TextDataset
from .learners.replay import ReplayBuffer
from .utils.logging import log_kv, timestamped_dir
from .utils.seed import set_seed


def load_cfg(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def get_device(pref: str = "auto") -> str:
    if pref == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return pref


def build_tasks(tasks_id: str, tasks_cfg: Dict) -> Dict[str, List[str]]:
    if tasks_id == "toy_text":
        spec = tasks_cfg.get("toy_text", {})
        return toy_text_tasks(n_per_task=spec.get("n_per_task", 200))
    elif tasks_id == "stream_text":
        spec = tasks_cfg.get("stream_text", {})
        return stream_text_tasks(n_per_task=spec.get("n_per_task", 500))
    raise ValueError(f"Unknown task spec {tasks_id}")


def dataloader_for_texts(
    tokenizer,
    texts: Sequence[str],
    *,
    block_size: int,
    batch_size: int,
) -> DataLoader:
    dataset = TextDataset(tokenizer, texts, block_size=block_size)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True)


def run_train(args: argparse.Namespace) -> None:
    cfg = load_cfg(args.config)
    set_seed(cfg.get("seed", 1337))

    device = get_device(cfg.get("device", "auto"))
    train_cfg = cfg.get("train", {})
    replay_cfg = cfg.get("replay", {})
    memory_cfg = cfg.get("memory", {})
    neuro_cfg = cfg.get("neurogenesis", {})
    eval_cfg = cfg.get("eval", {})
    mode = cfg.get("mode", "shared")
    hippo_priority = replay_cfg.get("hippo_priority", 0.5)

    out_dir = Path(timestamped_dir(cfg["logging"]["out_dir"]))

    tasks = build_tasks(args.tasks, cfg.get("tasks", {}))

    agent = LLMAgent(
        model_name=cfg["model_name"],
        lora_cfg=cfg.get("lora"),
        device=device,
        max_length=cfg.get("max_tokens", 128),
    )

    hippocampus = Hippocampus(dim=memory_cfg.get("dim", agent.embedding_dim))
    replay_buffer = ReplayBuffer(capacity=replay_cfg.get("capacity", 2048))
    pfc_cfg = cfg.get("prefrontal", {})
    prefrontal = PrefrontalCortex(
        replay_ratio=replay_cfg.get("ratio", 0.3),
        hippo_priority=hippo_priority,
        ucb_c=pfc_cfg.get("ucb_c", 1.0),
        use_ucb=pfc_cfg.get("use_ucb", False),
    )
    basal = BasalGanglia(mode=mode)
    neuro = Neurogenesis(**neuro_cfg)
    ewc = EWC(lambda_=cfg["ewc"]["lambda_"])

    eval_log: Dict[str, Dict] = {}
    task_order = prefrontal.plan_sequence(list(tasks.keys()))
    perplexity_table: Dict[str, Dict[str, float]] = {}

    for task_index, task_name in enumerate(task_order):
        adapter = basal.route(task_name)
        basal.ensure_adapter_for_training(adapter)
        neuro.register(adapter)
        neuro.touch(adapter)
        new_texts = tasks[task_name]

        buffer_samples = replay_buffer.sample(replay_cfg.get("sample_size", 128))

        query_batch = memory_cfg.get("query_batch_size", 16)
        hippo_queries = agent.embed_texts(new_texts[:query_batch])
        hippocampal_texts: List[str] = []
        if hippocampus.size() > 0 and len(hippo_queries):
            hippo_hits = hippocampus.recall(
                hippo_queries, k=replay_cfg.get("hippo_k", 8)
            )
            for hits in hippo_hits:
                for _, _, payload in hits:
                    hippocampal_texts.append(payload["text"])

        replay_texts = prefrontal.select_for_replay(
            buffer_samples,
            hippocampal_texts,
            replay_cfg.get("sample_size", 128),
        )
        replay_mix = prefrontal.last_replay_mix

        curriculum = prefrontal.mix_curriculum(new_texts, replay_texts)

        use_ewc = ewc.ready
        avg_loss, avg_ewc_penalty = agent.train_steps(
            adapter_name=adapter,
            new_texts=new_texts,
            steps=train_cfg.get("steps_per_task", 200),
            lr=train_cfg.get("lr", 2e-4),
            batch_size=train_cfg.get("batch_size", 8),
            replay_texts=replay_texts,
            ewc=ewc if use_ewc else None,
            gradient_clip=train_cfg.get("grad_clip", 1.0),
        )

        replay_buffer.add_batch(
            {"text": text, "task": task_name, "adapter": adapter} for text in new_texts
        )

        embeddings = agent.embed_texts(new_texts)
        hippocampus.encode(
            embeddings,
            [{"text": text, "task": task_name, "adapter": adapter} for text in new_texts],
        )
        hippocampus.compress(
            memory_cfg.get("max_entries", 4096),
            memory_cfg.get("coreset_size", 512),
        )

        ewc_pool = list(curriculum)
        random.shuffle(ewc_pool)
        ewc_limit = max(
            replay_cfg.get("sample_size", 128),
            train_cfg.get("batch_size", 8),
        )
        ewc_samples = ewc_pool[:ewc_limit]
        fisher_loader = dataloader_for_texts(
            agent.tokenizer,
            ewc_samples,
            block_size=agent.block_size,
            batch_size=train_cfg.get("batch_size", 8),
        )
        ewc.estimate_fisher(
            agent.model,
            fisher_loader,
            device=agent.device,
            max_batches=cfg["ewc"].get("fisher_batches", 8),
        )
        ewc.set_reference(agent.model)

        eval_perplexities: Dict[str, float] = {}
        adapter_missing: Dict[str, bool] = {}
        for eval_task, eval_texts in tasks.items():
            adapter_name = basal.route(eval_task)
            adapter_exists = (
                basal.mode != "isolated" or basal.has_adapter(adapter_name)
            )
            if not adapter_exists or not agent.has_adapter(adapter_name):
                adapter_missing[eval_task] = True
                eval_perplexities[eval_task] = float("nan")
                continue
            eval_perplexities[eval_task] = agent.perplexity(
                adapter_name,
                eval_texts[: eval_cfg.get("max_texts", 64)],
                batch_size=eval_cfg.get("batch_size", 8),
            )
            adapter_missing[eval_task] = False

        perplexity_table[task_name] = eval_perplexities
        metrics_summary = compute_bwt_fwt(perplexity_table)
        stage_metrics = metrics_summary["per_stage"].get(
            task_name, {"bwt": float("nan"), "fwt": float("nan")}
        )

        score = 1.0 / (1.0 + eval_perplexities[task_name])
        _, _ = neuro.consider(adapter, score)
        
        # Compute retention gain for utility-based neurogenesis
        retention_gain = 0.0
        if task_index > 0:
            # Measure improvement on past tasks
            past_perfs = []
            for past_task in task_order[:task_index]:
                if not adapter_missing.get(past_task, True):
                    past_perfs.append(1.0 / (1.0 + eval_perplexities[past_task]))
            if past_perfs:
                retention_gain = sum(past_perfs) / len(past_perfs)
        
        neuro.update_retention_gain(adapter, retention_gain)
        neuro.update_utilities()
        
        # Update UCB reward (retention_gain as reward signal)
        if pfc_cfg.get("use_ucb", False):
            prefrontal.update_reward(task_name, retention_gain)
        
        # Prune adapters below utility threshold
        pruned = neuro.prune_by_utility(protected=[agent.base_adapter, adapter])
        adapters_pruned = len(pruned)
        for adapter_name in pruned:
            if agent.delete_adapter(adapter_name):
                basal.drop_adapter(adapter_name)

        faiss_ratio = replay_mix["hippocampus"] / max(1, sum(replay_mix.values()))
        adapter_utilities = neuro.get_utilities()
        log_kv(
            title=f"After {task_name}",
            avg_loss=f"{avg_loss:.4f}",
            ewc_penalty_mean=f"{avg_ewc_penalty:.4f}",
            replay_size=str(len(replay_buffer)),
            hippocampus=str(hippocampus.size()),
            adapters=",".join(agent.adapters()),
            adapters_pruned=str(adapters_pruned),
            replay_faiss_k=str(replay_mix["hippocampus"]),
            replay_buffer_k=str(replay_mix["buffer"]),
            faiss_ratio=f"{faiss_ratio:.3f}",
        )

        eval_log[task_name] = {
            "perplexity": eval_perplexities,
            "ewc_penalty_mean": avg_ewc_penalty,
            "replay_buffer_size": len(replay_buffer),
            "hippocampus_size": hippocampus.size(),
            "adapters": agent.adapters(),
            "score": score,
            "replay_faiss_k": replay_mix["hippocampus"],
            "replay_buffer_k": replay_mix["buffer"],
            "faiss_ratio": faiss_ratio,
            "adapter_missing": adapter_missing,
            "adapters_pruned": adapters_pruned,
            "adapter_utilities": adapter_utilities,
            "retention_gain": retention_gain,
            "ucb_scores": prefrontal.last_ucb_scores if pfc_cfg.get("use_ucb", False) else {},
            "bwt": stage_metrics["bwt"],
            "fwt": stage_metrics["fwt"],
        }

    if perplexity_table:
        metrics_summary = compute_bwt_fwt(perplexity_table)
        eval_log["summary"] = metrics_summary["summary"]

    with open(out_dir / "eval_log.json", "w", encoding="utf-8") as handle:
        json.dump(eval_log, handle, indent=2)
    print(f"Saved eval log to {out_dir / Path('eval_log.json')}")


def run_eval(args: argparse.Namespace) -> None:
    log_path = Path(args.log_path)
    if not log_path.exists():
        raise FileNotFoundError(f"Log file not found: {log_path}")
    with open(log_path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    print(json.dumps(data, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="DynaLearn continual learning CLI")
    parser.add_argument(
        "command",
        choices=["train", "eval"],
        help="train (continual demo) or eval (dump saved log)",
    )
    parser.add_argument(
        "--config",
        default=str(Path(__file__).resolve().parent / "config" / "default.yaml"),
        help="Path to YAML config",
    )
    parser.add_argument(
        "--tasks",
        default="toy_text",
        help="Task curriculum identifier (default: toy_text)",
    )
    parser.add_argument(
        "--log-path",
        default="outputs/latest/eval_log.json",
        help="Eval log to print when running eval command",
    )
    args = parser.parse_args()

    if args.command == "train":
        run_train(args)
    else:
        run_eval(args)


if __name__ == "__main__":
    main()
