from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .metrics import TranslationMetrics


@dataclass(frozen=True)
class TranslationExample:
    source: str
    reference: str
    prediction: str
    bleu: float
    chrf: float


class ErrorAnalyzer:
    def __init__(self, metrics: TranslationMetrics | None = None) -> None:
        self.metrics = metrics or TranslationMetrics()

    def rank_examples(self, predictions: list[str], references: list[str], sources: list[str]) -> list[TranslationExample]:
        examples = []
        for prediction, reference, source in zip(predictions, references, sources):
            examples.append(
                TranslationExample(
                    source=source,
                    reference=reference,
                    prediction=prediction,
                    bleu=self.metrics.sentence_bleu(prediction, reference),
                    chrf=self.metrics.sentence_chrf(prediction, reference),
                )
            )
        return sorted(examples, key=lambda item: item.bleu)

    def best_and_worst(self, results: dict, direction: str = "mashi_to_english", n: int = 10) -> pd.DataFrame:
        direction_results = results[direction]
        ranked = self.rank_examples(
            predictions=direction_results["predictions"],
            references=direction_results["references"],
            sources=direction_results["sources"],
        )
        selected = [("worst", example) for example in ranked[:n]]
        selected.extend(("best", example) for example in ranked[-n:][::-1])
        return pd.DataFrame(
            [
                {
                    "group": group,
                    "bleu": round(example.bleu, 2),
                    "chrf": round(example.chrf, 2),
                    "source": example.source,
                    "reference": example.reference,
                    "prediction": example.prediction,
                }
                for group, example in selected
            ]
        )

    def length_score_table(self, results: dict, direction: str = "mashi_to_english") -> pd.DataFrame:
        direction_results = results[direction]
        rows = []
        for source, reference, prediction in zip(
            direction_results["sources"],
            direction_results["references"],
            direction_results["predictions"],
        ):
            rows.append(
                {
                    "source_length": len(source.split()),
                    "bleu": self.metrics.sentence_bleu(prediction, reference),
                    "chrf": self.metrics.sentence_chrf(prediction, reference),
                }
            )
        frame = pd.DataFrame(rows)
        if not frame.empty:
            frame["bleu_rank"] = np.argsort(np.argsort(frame["bleu"].to_numpy()))
        return frame
