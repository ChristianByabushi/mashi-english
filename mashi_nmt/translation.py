from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
import torch
from datasets import Dataset as HFDataset
from torch.utils.data import DataLoader

from .metrics import Score, TranslationMetrics


@dataclass(frozen=True)
class DirectionResult:
    score: Score
    predictions: list[str]
    references: list[str]
    sources: list[str]


@dataclass(frozen=True)
class EvaluationResult:
    loss: float | None
    mashi_to_english: DirectionResult
    english_to_mashi: DirectionResult | None = None


class Seq2SeqBatchTokenizer:
    def __init__(self, tokenizer, max_length: int = 128) -> None:
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __call__(self, batch: list[dict[str, str]], src_lang: str | None = None, tgt_lang: str | None = None) -> dict[str, torch.Tensor]:
        if src_lang and hasattr(self.tokenizer, "src_lang"):
            self.tokenizer.src_lang = src_lang
        if tgt_lang and hasattr(self.tokenizer, "tgt_lang"):
            self.tokenizer.tgt_lang = tgt_lang

        encoded = self.tokenizer(
            text=[example["src"] for example in batch],
            text_target=[example["tgt"] for example in batch],
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        labels = encoded["labels"]
        labels[labels == self.tokenizer.pad_token_id] = -100
        return {"input_ids": encoded["input_ids"], "attention_mask": encoded["attention_mask"], "labels": labels}


class BidirectionalCollator:
    def __init__(self, batch_tokenizer: Seq2SeqBatchTokenizer, mashi_lang: str, english_lang: str) -> None:
        self.batch_tokenizer = batch_tokenizer
        self.mashi_lang = mashi_lang
        self.english_lang = english_lang

    def __call__(self, batch: list[dict[str, str]]) -> dict[str, torch.Tensor]:
        if random.random() < 0.5:
            return self.batch_tokenizer(batch, src_lang=self.mashi_lang, tgt_lang=self.english_lang)
        flipped = [{"src": example["tgt"], "tgt": example["src"]} for example in batch]
        return self.batch_tokenizer(flipped, src_lang=self.english_lang, tgt_lang=self.mashi_lang)

class TranslationEvaluator:
    def __init__(
        self,
        tokenizer,
        metrics: TranslationMetrics | None = None,
        batch_size: int = 32,
        max_length: int = 128,
        num_beams: int = 4,
        device: str = "cuda",
    ) -> None:
        self.tokenizer = tokenizer
        self.metrics = metrics or TranslationMetrics()
        self.batch_size = batch_size
        self.max_length = max_length
        self.num_beams = num_beams
        self.device = device

    @torch.no_grad()
    def generate(
        self,
        model,
        dataset: HFDataset,
        forced_bos_token_id: int | None = None,
        src_lang: str | None = None,
        tgt_lang: str | None = None,
    ) -> DirectionResult:
        model.eval()
        model.to(self.device)
        if src_lang and hasattr(self.tokenizer, "src_lang"):
            self.tokenizer.src_lang = src_lang
        if tgt_lang and hasattr(self.tokenizer, "tgt_lang"):
            self.tokenizer.tgt_lang = tgt_lang

        predictions: list[str] = []
        references: list[str] = []
        sources: list[str] = []
        for start in range(0, len(dataset), self.batch_size):
            batch = dataset[start : start + self.batch_size]
            inputs = self.tokenizer(
                text=batch["src"],
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)
            generation_args = {"num_beams": self.num_beams, "max_length": self.max_length}
            if forced_bos_token_id is not None:
                generation_args["forced_bos_token_id"] = forced_bos_token_id
            output_ids = model.generate(**inputs, **generation_args)
            predictions.extend(self.tokenizer.batch_decode(output_ids, skip_special_tokens=True))
            references.extend(batch["tgt"])
            sources.extend(batch["src"])

        return DirectionResult(
            score=self.metrics.corpus(predictions, references),
            predictions=predictions,
            references=references,
            sources=sources,
        )

    @torch.no_grad()
    def loss(self, model, dataset: HFDataset, collate_fn) -> float:
        model.eval()
        model.to(self.device)
        losses: list[float] = []
        for batch in DataLoader(dataset, batch_size=self.batch_size, shuffle=False, collate_fn=collate_fn):
            batch = {key: value.to(self.device) for key, value in batch.items()}
            losses.append(float(model(**batch).loss.item()))
        return float(np.mean(losses)) if losses else 0.0

    def evaluate(
        self,
        model,
        dataset: HFDataset,
        collate_fn=None,
        eval_both_directions: bool = False,
        mashi_lang: str | None = None,
        english_lang: str | None = None,
        mashi_forced_bos: int | None = None,
        english_forced_bos: int | None = None,
    ) -> EvaluationResult:
        validation_loss = self.loss(model, dataset, collate_fn) if collate_fn else None
        mashi_to_english = self.generate(
            model,
            dataset,
            forced_bos_token_id=english_forced_bos,
            src_lang=mashi_lang,
            tgt_lang=english_lang,
        )
        english_to_mashi = None
        if eval_both_directions:
            if not mashi_lang or not english_lang:
                raise ValueError("Both language codes are required for bidirectional evaluation.")
            flipped = HFDataset.from_dict({"src": dataset["tgt"], "tgt": dataset["src"]})
            english_to_mashi = self.generate(
                model,
                flipped,
                forced_bos_token_id=mashi_forced_bos,
                src_lang=english_lang,
                tgt_lang=mashi_lang,
            )
        return EvaluationResult(validation_loss, mashi_to_english, english_to_mashi)
