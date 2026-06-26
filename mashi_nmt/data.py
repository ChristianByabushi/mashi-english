from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import Dataset as HFDataset

from .config import DataConfig


@dataclass(frozen=True)
class CorpusSplits:
    train: HFDataset
    validation: HFDataset
    test: HFDataset


@dataclass(frozen=True)
class CorpusStats:
    pairs: int
    source_average_length: float
    source_max_length: int
    source_vocabulary_size: int
    target_average_length: float
    target_max_length: int
    target_vocabulary_size: int
    source_lengths: list[int]
    target_lengths: list[int]


class CorpusLoader:
    def __init__(self, config: DataConfig) -> None:
        self.config = config

    def load(self) -> CorpusSplits:
        train_df = self._read_table(self.config.train_path)
        train_df = self._clean(train_df)

        if self.config.validation_path:
            validation_df = self._clean(self._read_table(self.config.validation_path))
            test_df = self._clean(self._read_table(self.config.test_path)) if self.config.test_path else validation_df
        else:
            train_df, validation_df, test_df = self._split_train_validation_test(train_df)

        if self.config.max_train_examples and self.config.max_train_examples < len(train_df):
            train_df = train_df.sample(self.config.max_train_examples, random_state=self.config.seed)

        return CorpusSplits(
            train=self._to_hf_dataset(train_df),
            validation=self._to_hf_dataset(validation_df),
            test=self._to_hf_dataset(test_df),
        )

    def _read_table(self, path: Path | str | None) -> pd.DataFrame:
        if path is None:
            raise ValueError("Dataset path is required.")
        path = Path(path)
        if path.suffix.lower() in {".xlsx", ".xls"}:
            return pd.read_excel(path)
        return pd.read_csv(path)

    def _clean(self, frame: pd.DataFrame) -> pd.DataFrame:
        src = self.config.source_column
        tgt = self.config.target_column
        cleaned = frame.dropna(subset=[src, tgt]).copy()
        cleaned[src] = cleaned[src].astype(str).str.strip()
        cleaned[tgt] = cleaned[tgt].astype(str).str.strip()
        return cleaned[(cleaned[src] != "") & (cleaned[tgt] != "")]

    def _split_train_validation_test(self, frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        shuffled = frame.sample(frac=1, random_state=self.config.seed).reset_index(drop=True)
        total = len(shuffled)
        validation_size = int(total * self.config.validation_ratio)
        test_size = int(total * self.config.test_ratio)
        validation = shuffled.iloc[:validation_size]
        test = shuffled.iloc[validation_size : validation_size + test_size]
        train = shuffled.iloc[validation_size + test_size :]
        return train, validation, test

    def _to_hf_dataset(self, frame: pd.DataFrame) -> HFDataset:
        return HFDataset.from_dict(
            {
                "src": frame[self.config.source_column].tolist(),
                "tgt": frame[self.config.target_column].tolist(),
            }
        )


class CorpusProfiler:
    @staticmethod
    def tokenize(sentence: str) -> list[str]:
        normalized = sentence.replace("â€™", "'")
        normalized = re.sub(r"\s+", " ", normalized).strip()
        return normalized.split()

    def describe(self, dataset: HFDataset) -> CorpusStats:
        source_lengths = [len(self.tokenize(example["src"])) for example in dataset]
        target_lengths = [len(self.tokenize(example["tgt"])) for example in dataset]
        source_vocab = {word for example in dataset for word in self.tokenize(example["src"])}
        target_vocab = {word for example in dataset for word in self.tokenize(example["tgt"])}
        return CorpusStats(
            pairs=len(dataset),
            source_average_length=float(np.mean(source_lengths)) if source_lengths else 0.0,
            source_max_length=max(source_lengths, default=0),
            source_vocabulary_size=len(source_vocab),
            target_average_length=float(np.mean(target_lengths)) if target_lengths else 0.0,
            target_max_length=max(target_lengths, default=0),
            target_vocabulary_size=len(target_vocab),
            source_lengths=source_lengths,
            target_lengths=target_lengths,
        )

    def word_frequencies(self, dataset: HFDataset, key: str) -> Counter:
        words: list[str] = []
        for example in dataset:
            cleaned = [re.sub(r"^\W+|\W+$", "", word.lower()) for word in example[key].split()]
            words.extend(word for word in cleaned if word)
        return Counter(words)
