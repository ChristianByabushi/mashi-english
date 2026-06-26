from __future__ import annotations

from dataclasses import dataclass

import sacrebleu


@dataclass(frozen=True)
class Score:
    bleu: float
    chrf: float


class TranslationMetrics:
    def corpus(self, predictions: list[str], references: list[str]) -> Score:
        return Score(
            bleu=sacrebleu.corpus_bleu(predictions, [references]).score,
            chrf=sacrebleu.corpus_chrf(predictions, [references]).score,
        )

    def sentence_bleu(self, prediction: str, reference: str) -> float:
        return sacrebleu.sentence_bleu(prediction, [reference]).score

    def sentence_chrf(self, prediction: str, reference: str) -> float:
        return sacrebleu.sentence_chrf(prediction, [reference]).score
