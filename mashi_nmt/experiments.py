from __future__ import annotations

import random

import numpy as np
import torch

from .config import ExperimentConfig, MODEL_REGISTRY, ModelConfig
from .data import CorpusLoader, CorpusProfiler
from .models import ModelFactory
from .training import Seq2SeqFineTuner, configure_wandb
from .translation import BidirectionalCollator, Seq2SeqBatchTokenizer, TranslationEvaluator


class DeviceResolver:
    @staticmethod
    def resolve(device: str) -> str:
        if device == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return device


class Reproducibility:
    @staticmethod
    def seed_everything(seed: int) -> None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


class ExperimentRunner:
    def __init__(self, config: ExperimentConfig) -> None:
        self.config = config
        self.device = DeviceResolver.resolve(config.runtime.device)
        Reproducibility.seed_everything(config.runtime.seed)

    def load_data(self):
        return CorpusLoader(self.config.data).load()

    def profile(self) -> dict:
        splits = self.load_data()
        stats = CorpusProfiler().describe(splits.train)
        return {
            "train_pairs": stats.pairs,
            "source_avg_len": stats.source_average_length,
            "target_avg_len": stats.target_average_length,
            "source_vocab": stats.source_vocabulary_size,
            "target_vocab": stats.target_vocabulary_size,
        }

    def zero_shot(self, model_keys: list[str] | None = None) -> dict[str, dict]:
        splits = self.load_data()
        results: dict[str, dict] = {}
        for model_key in model_keys or ["nllb-zero-shot", "mbart-zero-shot", "m2m-zero-shot"]:
            loaded = ModelFactory().load(MODEL_REGISTRY[model_key])
            evaluation = self._evaluate_loaded_model(loaded, splits.test)
            results[model_key] = self._serialize_evaluation(evaluation)
            self._clear_cuda()
        return results

    def fine_tune(self, model_key: str) -> dict:
        splits = self.load_data()
        model_config = MODEL_REGISTRY[model_key]
        loaded = ModelFactory().load(model_config)
        configure_wandb(
            enabled=self.config.runtime.use_wandb,
            project=self.config.runtime.wandb_project,
            run_name=model_config.name,
            config={"model": model_config.model_id, "batch_size": self.config.training.batch_size},
        )
        trainer = Seq2SeqFineTuner(
            training=self.config.training,
            checkpoint_dir=self.config.runtime.checkpoint_dir,
            device=self.device,
            use_wandb=self.config.runtime.use_wandb,
        )
        history = trainer.fit(
            model=loaded.model,
            tokenizer=loaded.tokenizer,
            train_dataset=splits.train,
            validation_dataset=splits.validation,
            model_name=model_key,
            mashi_lang=model_config.languages.mashi,
            english_lang=model_config.languages.english,
        )
        evaluation = self._evaluate_loaded_model(loaded, splits.test)
        return {"history": history.as_dict(), "test": self._serialize_evaluation(evaluation)}

    def _evaluate_loaded_model(self, loaded, dataset):
        config: ModelConfig = loaded.config
        batch_tokenizer = Seq2SeqBatchTokenizer(loaded.tokenizer, max_length=self.config.training.max_length)
        collator = BidirectionalCollator(
            batch_tokenizer,
            mashi_lang=config.languages.mashi,
            english_lang=config.languages.english,
        )
        evaluator = TranslationEvaluator(
            tokenizer=loaded.tokenizer,
            batch_size=self.config.training.batch_size,
            max_length=self.config.training.max_length,
            num_beams=self.config.training.num_beams,
            device=self.device,
        )
        return evaluator.evaluate(
            loaded.model,
            dataset,
            collate_fn=collator,
            eval_both_directions=True,
            mashi_lang=config.languages.mashi,
            english_lang=config.languages.english,
            mashi_forced_bos=loaded.mashi_token_id,
            english_forced_bos=loaded.english_token_id,
        )

    def _serialize_evaluation(self, evaluation) -> dict:
        payload = {
            "loss": evaluation.loss,
            "mashi_to_english": {
                "bleu": evaluation.mashi_to_english.score.bleu,
                "chrf": evaluation.mashi_to_english.score.chrf,
                "predictions": evaluation.mashi_to_english.predictions,
                "references": evaluation.mashi_to_english.references,
                "sources": evaluation.mashi_to_english.sources,
            },
        }
        if evaluation.english_to_mashi:
            payload["english_to_mashi"] = {
                "bleu": evaluation.english_to_mashi.score.bleu,
                "chrf": evaluation.english_to_mashi.score.chrf,
                "predictions": evaluation.english_to_mashi.predictions,
                "references": evaluation.english_to_mashi.references,
                "sources": evaluation.english_to_mashi.sources,
            }
        return payload

    @staticmethod
    def _clear_cuda() -> None:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
