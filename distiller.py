"""NeST-KD trainer: teacher cache, graph, pool loader, training loop, evaluation."""

import json
import os
import random
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import optim
from torch.amp import GradScaler
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer, get_scheduler
from transformers import __version__ as transformers_version

from src.cache_teacher import (
    cache_teacher_embeddings,
    check_cache_provenance,
    load_cached_embeddings,
    validate_cached_embeddings,
)
from src.distill.benchmarks import add_domain_averages, print_evaluation_table
from src.distill.checkpointing import save_student_weights
from src.distill.numerics import assert_module_parameters_finite
from src.distill.steps.nest import step as nest_step
from src.distill.telemetry import new_run_id, write_run_manifest
from src.evaluation.evaluation_automodel import (
    eval_classification_task,
    eval_pair_task,
    eval_sts_task,
    test_cls_tasks,
    test_pair_tasks,
    test_sts_tasks,
)
from src.methods.nest import build_criterion, build_data, dedup_anchor_texts


def elapsed_ms_to_seconds(elapsed_ms: float) -> float:
    """`torch.cuda.Event.elapsed_time` returns milliseconds."""
    return float(elapsed_ms) / 1000.0


class KnowledgeDistiller:
    def __init__(self, config):
        self.config = config
        self.global_step = 0
        self.current_epoch = 0
        self.current_step = 0
        self._saved_student_weight_epochs = set()
        # Identifies every file this run writes (all logs are opened in append mode).
        self.run_id = new_run_id()
        # Cumulative student forward-pass budget, incremented by the training step.
        self.encoded_texts_total = 0
        self.encoded_tokens_total = 0
        self.setup_seed(config.seed)
        self.setup_devices()
        self.setup_models()
        self.setup_data()
        self.setup_training()
        self.criterion = build_criterion(self, config)

        self.step_times = []
        self.ma_window = deque(maxlen=50)
        self.warmup_steps = 10

    def setup_seed(self, seed: int):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        print(f"Done setup_seed with seed={seed}")

    def setup_devices(self):
        if torch.cuda.device_count() >= 2:
            self.device_s = torch.device("cuda:0")  # student
            self.device_t = torch.device("cuda:1")  # teacher (cache build only)
            print(f"Using 2 GPUs: Student on {self.device_s}, Teacher on {self.device_t}")
        elif torch.cuda.is_available():
            self.device_s = self.device_t = torch.device("cuda:0")
            print("Using 1 GPU: student and teacher on cuda:0")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            self.device_s = self.device_t = torch.device("mps")
            print("Using Apple Silicon MPS device")
        else:
            self.device_s = self.device_t = torch.device("cpu")
            print("[WARN] No GPU -> CPU training")

    def setup_models(self):
        cfg = self.config
        # The teacher is only needed to build its embedding cache.
        self._teacher_cache_ready = Path(cfg.cache_path).is_file()
        self.tok_student = AutoTokenizer.from_pretrained(cfg.student_model_name, use_fast=True)
        if self._teacher_cache_ready:
            self.tok_teacher = None
            print("Teacher cache found; skipping teacher tokenizer/model loading")
        else:
            self.tok_teacher = AutoTokenizer.from_pretrained(
                cfg.teacher_model_name, trust_remote_code=True, use_fast=True
            )

        print(f"Loading student model: {cfg.student_model_name}")
        dtypes = {
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
        }
        if cfg.student_dtype not in dtypes or cfg.teacher_dtype not in (*dtypes, "auto"):
            raise ValueError(
                f"Unsupported student_dtype={cfg.student_dtype!r} or "
                f"teacher_dtype={cfg.teacher_dtype!r}; expected one of {sorted(dtypes)} "
                "(teacher also: 'auto')"
            )
        try:
            transformers_major = int(transformers_version.split(".", maxsplit=1)[0])
        except (TypeError, ValueError):
            transformers_major = 4
        dtype_argument = "dtype" if transformers_major >= 5 else "torch_dtype"
        self.model_student = AutoModel.from_pretrained(
            cfg.student_model_name, **{dtype_argument: dtypes[cfg.student_dtype]}
        )

        if self._teacher_cache_ready:
            self.model_teacher = None
        else:
            print(f"Loading teacher model: {cfg.teacher_model_name}")
            self.model_teacher = AutoModel.from_pretrained(
                cfg.teacher_model_name,
                trust_remote_code=True,
                # Always explicit: the default is float32 in transformers 4, "auto" in 5.
                **{dtype_argument: "auto" if cfg.teacher_dtype == "auto" else dtypes[cfg.teacher_dtype]},
            )
            print(f"Teacher dtype: {next(self.model_teacher.parameters()).dtype}")

        self.model_student.to(self.device_s)
        if self.model_teacher is not None:
            self.model_teacher.to(self.device_t)
            self.model_teacher.eval()
            for p in self.model_teacher.parameters():
                p.requires_grad_(False)
        assert_module_parameters_finite(self.model_student, "Student model after load")

    def setup_data(self):
        cfg = self.config
        print(f"Loading training data from: {cfg.train_data_path}")
        df = pd.read_csv(cfg.train_data_path)
        anchor_texts = dedup_anchor_texts(df, cfg.text_column)

        cache_path = Path(cfg.cache_path)
        if cache_path.exists():
            print(f"Loading cached teacher embeddings from: {cache_path}")
            # Shape checks cannot tell two teachers of the same width apart.
            check_cache_provenance(
                str(cache_path),
                {
                    "teacher_model_name": cfg.teacher_model_name,
                    "pooling_method": cfg.pooling_method,
                    "normalize": bool(cfg.normalize_cache),
                },
            )
            teacher_cls = load_cached_embeddings(str(cache_path))
        else:
            print("Cache not found. Pre-computing teacher embeddings...")
            os.makedirs(cache_path.parent, exist_ok=True)
            teacher_cls = cache_teacher_embeddings(
                model_teacher=self.model_teacher,
                texts=anchor_texts,
                tokenizer=self.tok_teacher,
                max_length=cfg.max_length,
                device=self.device_t,
                pooling_method=cfg.pooling_method,
                normalize=cfg.normalize_cache,
                dtype=torch.float32 if cfg.cache_dtype == "float32" else torch.float16,
                cache_path=str(cache_path),
                teacher_model_name=cfg.teacher_model_name,
            )
        print(f"Teacher embeddings: {tuple(teacher_cls.shape)}")
        if len(teacher_cls) != len(anchor_texts):
            raise ValueError(
                f"Cached teacher embeddings have {len(teacher_cls)} rows but the "
                f"deduplicated corpus has {len(anchor_texts)}. Remove or regenerate {cache_path}."
            )
        validate_cached_embeddings(teacher_cls, len(anchor_texts), cache_path=str(cache_path))
        self.teacher_cls_all = teacher_cls

        # The teacher is not needed after caching.
        del self.model_teacher
        self.model_teacher = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        self.train_ds, self.collate_fn = build_data(self, anchor_texts, teacher_cls)
        # The loss relates the anchors of a batch to each other, so a short final
        # batch would optimize a different objective: drop it.
        self.train_loader = DataLoader(
            self.train_ds,
            collate_fn=self.collate_fn,
            pin_memory=True,
            num_workers=cfg.num_workers,
            persistent_workers=cfg.num_workers > 0,
            batch_size=cfg.batch_size,
            shuffle=True,
            drop_last=True,
        )
        print(f"Training anchors: {len(self.train_ds)}, batches per epoch: {len(self.train_loader)}")

    def build_scheduler(self):
        """Linear warmup, then cosine decay to min_lr."""
        cfg = self.config
        total_steps = len(self.train_loader) * int(cfg.epochs)
        return get_scheduler(
            name="cosine_with_min_lr",
            optimizer=self.optimizer,
            num_warmup_steps=int(total_steps * cfg.warmup_ratio),
            num_training_steps=total_steps,
            scheduler_specific_kwargs={"min_lr_rate": cfg.min_lr / cfg.learning_rate},
        )

    def setup_training(self):
        cfg = self.config
        self.optimizer = optim.AdamW(list(self.model_student.parameters()), lr=cfg.learning_rate)
        self.scaler = GradScaler("cuda", enabled=torch.cuda.is_available())
        self.scheduler = self.build_scheduler()
        if cfg.save_dir:
            os.makedirs(cfg.save_dir, exist_ok=True)
            print(f"Outputs will be saved to: {cfg.save_dir}")

    def train_step(self, batch: dict) -> tuple[torch.Tensor, dict]:
        return nest_step(self, batch)

    def train_epoch(self, epoch: int):
        self.model_student.train()
        self.current_epoch = epoch
        self.step_times = []

        total_loss = 0.0
        n_items = 0
        avg_loss = 0.0
        metric_totals = {}
        epoch_step_times = []
        peak_memory_mb = 0.0
        step_records: list[dict] = []

        interactive_progress = sys.stderr.isatty()
        device_count = torch.cuda.device_count()
        pbar = tqdm(
            self.train_loader,
            desc=f"Epoch {epoch + 1}/{self.config.epochs}",
            disable=not interactive_progress,
        )
        total_steps = len(self.train_loader)
        log_interval = max(1, total_steps // 10)

        # CUDA events time the step without forcing extra synchronization.
        use_events = torch.cuda.is_available()
        start_event = torch.cuda.Event(enable_timing=True) if use_events else None
        end_event = torch.cuda.Event(enable_timing=True) if use_events else None

        for step, batch in enumerate(pbar):
            self.current_step = step
            t0 = time.perf_counter()
            if use_events:
                start_event.record()

            loss, metrics = self.train_step(batch)

            if use_events:
                end_event.record()
            self.global_step += 1
            bs = int(batch["idx"].size(0))
            loss_value = loss.item()
            if use_events:
                end_event.synchronize()
                dt = elapsed_ms_to_seconds(start_event.elapsed_time(end_event))
            else:
                dt = time.perf_counter() - t0
            epoch_step_times.append(dt)
            total_loss += loss_value * bs
            n_items += bs
            avg_loss = total_loss / max(1, n_items)
            numeric = {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))}
            for key, value in numeric.items():
                metric_totals[key] = metric_totals.get(key, 0.0) + value * bs
            step_records.append(
                {
                    "epoch": epoch + 1,
                    "global_step": self.global_step,
                    "step": step,
                    "batch_size": bs,
                    "loss": float(loss_value),
                    "step_seconds": float(dt),
                    # train_step() already called scheduler.step(): next step's rate.
                    "lr_next": float(self.optimizer.param_groups[0]["lr"]),
                    **numeric,
                }
            )
            if step >= self.warmup_steps:
                self.step_times.append(dt)
                self.ma_window.append(dt)
            peak_memory_mb = max(
                peak_memory_mb,
                max(
                    (torch.cuda.memory_allocated(d) / 1024**2 for d in range(device_count)),
                    default=0.0,
                ),
            )

            reporting = (
                interactive_progress
                or (step + 1) % log_interval == 0
                or step + 1 == total_steps
            )
            if not reporting:
                continue
            postfix = {"avg_loss": f"{avg_loss:.4f}"}
            for dev_id in range(device_count):
                mem_alloc = torch.cuda.memory_allocated(dev_id) / 1024**2
                mem_reserved = torch.cuda.memory_reserved(dev_id) / 1024**2
                postfix[f"gpu{dev_id}"] = f"{mem_alloc:.0f}/{mem_reserved:.0f}MB"
            if self.step_times:
                avg_step = sum(self.step_times) / len(self.step_times)
                ma_step = sum(self.ma_window) / len(self.ma_window)
                postfix["ms/step"] = f"{avg_step * 1000:.1f}"
                postfix["it/s"] = f"{1.0 / ma_step:.2f}"
            for label, key in (("cal", "loss_cal"), ("row", "loss_row_weighted"), ("grad", "grad_norm")):
                value = metrics.get(key)
                if isinstance(value, (int, float)):
                    postfix[label] = f"{value:.4f}"
            if interactive_progress:
                pbar.set_postfix(postfix)
            else:
                details = "  ".join(f"{key}={value}" for key, value in postfix.items())
                print(
                    f"[Epoch {epoch + 1}/{self.config.epochs}] "
                    f"step {step + 1}/{total_steps}  {details}",
                    flush=True,
                )

        if self.step_times:
            epoch_avg = sum(self.step_times) / len(self.step_times)
            print(
                f"[Epoch {epoch + 1}] Avg step time = {epoch_avg * 1000:.2f} ms "
                f"({1.0 / epoch_avg:.2f} it/s)"
            )
        self.log_step_records(step_records)
        epoch_means = {key: value / max(1, n_items) for key, value in metric_totals.items()}
        shown = [
            k
            for k in ("loss_total", "loss_cal", "loss_row", "row_share", "pool_size",
                      "row_count", "row_eff_denom", "row_exposed_mass")
            if k in epoch_means
        ]
        if shown:
            body = "  ".join(f"{k}={epoch_means[k]:.4f}" for k in shown)
            print(f"[Epoch {epoch + 1}] mean over {n_items} anchors: {body}")

        self.last_epoch_metrics = {
            "epoch": epoch + 1,
            "loss": avg_loss,
            "mean_step_seconds": (
                sum(epoch_step_times) / len(epoch_step_times) if epoch_step_times else 0.0
            ),
            "peak_memory_mb": peak_memory_mb,
            "encoded_texts_cum": self.encoded_texts_total,
            "encoded_tokens_cum": self.encoded_tokens_total,
            **epoch_means,
        }
        return avg_loss

    def evaluate(self, final: bool = False):
        """The nine test tasks (paper Tables 1, 3, 4)."""
        classification = eval_classification_task(
            self.model_student, test_cls_tasks, self.tok_student
        )
        pair = eval_pair_task(self.model_student, test_pair_tasks, self.tok_student)
        sts = eval_sts_task(self.model_student, test_sts_tasks, self.tok_student)
        results = add_domain_averages(
            {"classification": classification, "pair": pair, "sts": sts}
        )
        print_evaluation_table(self.current_epoch, "test", results, final=final)
        return results

    def log_step_records(self, records: list[dict]):
        """Append one JSONL line per training step to `step_metrics.jsonl`."""
        if not records or not self.config.save_dir:
            return
        os.makedirs(self.config.save_dir, exist_ok=True)
        path = os.path.join(self.config.save_dir, "step_metrics.jsonl")
        with open(path, "a", encoding="utf-8") as handle:
            handle.writelines(
                json.dumps({"run_id": self.run_id, **record}, default=float, sort_keys=True) + "\n"
                for record in records
            )

    def log_experiment_record(self, record: dict[str, Any]):
        """Append one JSONL line to `metrics.jsonl` (per epoch, and the final test)."""
        if not self.config.save_dir:
            return
        os.makedirs(self.config.save_dir, exist_ok=True)
        path = os.path.join(self.config.save_dir, "metrics.jsonl")
        payload = {"run_id": self.run_id, "method": "nest_lite" if self.config.pool_cap else "nest", "seed": self.config.seed, **record}
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, default=float, sort_keys=True) + "\n")

    def train(self):
        cfg = self.config
        write_run_manifest(
            cfg.save_dir, self.run_id, cfg, artifact=getattr(self, "nest_artifact", None)
        )
        print("\n" + "=" * 60)
        print("Starting " + ("NeST-Lite" if cfg.pool_cap else "NeST-KD") + " training")
        print(f"Student: {cfg.student_model_name}")
        print(f"Teacher: {cfg.teacher_model_name}")
        print(f"Epochs: {cfg.epochs}  Batch size (anchors): {cfg.batch_size}  LR: {cfg.learning_rate}")
        print("=" * 60 + "\n")

        epoch_results = None
        for epoch in range(cfg.epochs):
            self.current_epoch = epoch
            self.train_epoch(epoch)
            # No epoch selection: by default only the final model is evaluated.
            epoch_results = None
            eval_every = int(cfg.eval_every)
            if eval_every > 0 and (epoch + 1) % eval_every == 0:
                epoch_results = self.evaluate()
            self.log_experiment_record({"train": self.last_epoch_metrics, "test": epoch_results})

        print("\nTraining completed!")
        save_student_weights(self, cfg.epochs - 1)
        if epoch_results is not None:
            print(f"Final test scores are the Epoch {cfg.epochs} table above.")
        else:
            test_results = self.evaluate(final=True)
            self.log_experiment_record({"test": test_results})
