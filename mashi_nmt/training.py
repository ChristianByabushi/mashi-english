from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .config import TrainingConfig
from .translation import BidirectionalCollator, Seq2SeqBatchTokenizer, TranslationEvaluator


@dataclass
class TrainingHistory:
    train_loss: list[float] = field(default_factory=list)
    validation_loss: list[float] = field(default_factory=list)
    validation_bleu: list[float] = field(default_factory=list)
    validation_chrf: list[float] = field(default_factory=list)
    peak_gpu_mb: list[float] = field(default_factory=list)
    epoch_seconds: list[float] = field(default_factory=list)

    def as_dict(self) -> dict[str, list[float]]:
        return {
            "train_loss": self.train_loss,
            "val_loss": self.validation_loss,
            "val_bleu": self.validation_bleu,
            "val_chrf": self.validation_chrf,
            "peak_gpu_mb": self.peak_gpu_mb,
            "epoch_time": self.epoch_seconds,
        }


class Seq2SeqFineTuner:
    def __init__(
        self,
        training: TrainingConfig,
        checkpoint_dir: Path,
        device: str,
        use_wandb: bool = False,
    ) -> None:
        self.training = training
        self.checkpoint_dir = checkpoint_dir
        self.device = device
        self.use_wandb = use_wandb

    def fit(self, model, tokenizer, train_dataset, validation_dataset, model_name: str, mashi_lang: str, english_lang: str) -> TrainingHistory:
        batch_tokenizer = Seq2SeqBatchTokenizer(tokenizer, max_length=self.training.max_length)
        collate_fn = batch_tokenizer
        if self.training.bidirectional:
            collate_fn = BidirectionalCollator(batch_tokenizer, mashi_lang=mashi_lang, english_lang=english_lang)

        model.to(self.device)
        optimizer = torch.optim.AdamW(
            filter(lambda parameter: parameter.requires_grad, model.parameters()),
            lr=self.training.learning_rate,
            weight_decay=self.training.weight_decay,
        )
        evaluator = TranslationEvaluator(
            tokenizer=tokenizer,
            batch_size=self.training.batch_size,
            max_length=self.training.max_length,
            num_beams=self.training.num_beams,
            device=self.device,
        )
        history = TrainingHistory()
        best_bleu = -1.0
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        for epoch in range(self.training.epochs):
            started_at = time.time()
            model.train()
            losses: list[float] = []
            for batch in DataLoader(train_dataset, batch_size=self.training.batch_size, shuffle=True, collate_fn=collate_fn):
                batch = {key: value.to(self.device) for key, value in batch.items()}
                loss = model(**batch).loss
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                losses.append(float(loss.item()))

            evaluation = evaluator.evaluate(
                model=model,
                dataset=validation_dataset,
                collate_fn=collate_fn,
                eval_both_directions=True,
                mashi_lang=mashi_lang,
                english_lang=english_lang,
                mashi_forced_bos=tokenizer.convert_tokens_to_ids(mashi_lang),
                english_forced_bos=tokenizer.convert_tokens_to_ids(english_lang),
            )
            history.train_loss.append(float(np.mean(losses)) if losses else 0.0)
            history.validation_loss.append(float(evaluation.loss or 0.0))
            history.validation_bleu.append(evaluation.mashi_to_english.score.bleu)
            history.validation_chrf.append(evaluation.mashi_to_english.score.chrf)
            history.epoch_seconds.append(time.time() - started_at)
            if torch.cuda.is_available():
                history.peak_gpu_mb.append(torch.cuda.max_memory_allocated() / (1024 * 1024))
            self._wandb_log(epoch, history)

            if evaluation.mashi_to_english.score.bleu > best_bleu:
                best_bleu = evaluation.mashi_to_english.score.bleu
                self._save_checkpoint(model_name, model, optimizer, history, epoch)

        return history

    def _save_checkpoint(self, model_name: str, model, optimizer, history: TrainingHistory, epoch: int) -> None:
        path = self.checkpoint_dir / f"{model_name}_best.pt"
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "history": history.as_dict(),
            },
            path,
        )

    def _wandb_log(self, epoch: int, history: TrainingHistory) -> None:
        if not self.use_wandb:
            return
        import wandb

        payload = {
            "epoch": epoch + 1,
            "train_loss": history.train_loss[-1],
            "val_loss": history.validation_loss[-1],
            "val_bleu": history.validation_bleu[-1],
            "val_chrf": history.validation_chrf[-1],
            "epoch_time": history.epoch_seconds[-1],
        }
        if history.peak_gpu_mb:
            payload["peak_gpu_mb"] = history.peak_gpu_mb[-1]
        wandb.log(payload)


def configure_wandb(enabled: bool, project: str, run_name: str, config: dict) -> None:
    if not enabled:
        return
    api_key = os.getenv("WANDB_API_KEY")
    if not api_key:
        raise RuntimeError("WANDB_API_KEY must be set when Weights & Biases logging is enabled.")
    import wandb

    wandb.login(key=api_key)
    wandb.init(project=project, name=run_name, config=config)
