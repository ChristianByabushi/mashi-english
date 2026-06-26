from __future__ import annotations

from dataclasses import dataclass

import torch

from .config import ModelConfig


@dataclass
class LoadedModel:
    model: object
    tokenizer: object
    config: ModelConfig

    @property
    def mashi_token_id(self) -> int | None:
        return ModelFactory.language_token_id(self.tokenizer, self.config.family, self.config.languages.mashi)

    @property
    def english_token_id(self) -> int | None:
        return ModelFactory.language_token_id(self.tokenizer, self.config.family, self.config.languages.english)


class ModelFactory:
    def load(self, config: ModelConfig) -> LoadedModel:
        if config.family == "nllb":
            return self._load_nllb(config)
        if config.family == "mbart":
            return self._load_mbart(config)
        if config.family == "m2m100":
            return self._load_m2m100(config)
        raise ValueError(f"Unsupported model family: {config.family}")

    def _load_nllb(self, config: ModelConfig) -> LoadedModel:
        from transformers import AutoConfig, AutoModelForSeq2SeqLM, NllbTokenizer

        hf_config = AutoConfig.from_pretrained(config.model_id)
        if config.lora:
            hf_config.tie_word_embeddings = False
        tokenizer = NllbTokenizer.from_pretrained(config.model_id)
        if config.add_mashi_token:
            tokenizer.add_special_tokens({"additional_special_tokens": [config.languages.mashi]})
        model = AutoModelForSeq2SeqLM.from_pretrained(config.model_id, config=hf_config, torch_dtype=self._dtype(config))
        if config.add_mashi_token:
            model.resize_token_embeddings(len(tokenizer))
            self._initialize_token_embedding(
                model=model,
                tokenizer=tokenizer,
                target_token=config.languages.mashi,
                source_token=config.mashi_initialization_token,
            )
        if config.lora:
            model = self._apply_lora(model, config)
        return LoadedModel(model=model, tokenizer=tokenizer, config=config)

    def _load_mbart(self, config: ModelConfig) -> LoadedModel:
        from transformers import MBart50TokenizerFast, MBartForConditionalGeneration

        tokenizer = MBart50TokenizerFast.from_pretrained(config.model_id)
        tokenizer.src_lang = config.languages.mashi
        tokenizer.tgt_lang = config.languages.english
        model = MBartForConditionalGeneration.from_pretrained(config.model_id, torch_dtype=self._dtype(config))
        return LoadedModel(model=model, tokenizer=tokenizer, config=config)

    def _load_m2m100(self, config: ModelConfig) -> LoadedModel:
        from transformers import M2M100ForConditionalGeneration, M2M100Tokenizer

        tokenizer = M2M100Tokenizer.from_pretrained(config.model_id)
        tokenizer.src_lang = config.languages.mashi
        tokenizer.tgt_lang = config.languages.english
        model = M2M100ForConditionalGeneration.from_pretrained(config.model_id, torch_dtype=self._dtype(config))
        return LoadedModel(model=model, tokenizer=tokenizer, config=config)

    def _apply_lora(self, model, config: ModelConfig):
        from peft import LoraConfig, TaskType, get_peft_model

        if config.lora is None:
            return model
        lora_config = LoraConfig(
            task_type=TaskType.SEQ_2_SEQ_LM,
            r=config.lora.rank,
            lora_alpha=config.lora.alpha,
            lora_dropout=config.lora.dropout,
            target_modules=list(config.lora.target_modules),
            bias=config.lora.bias,
        )
        return get_peft_model(model, lora_config)

    def _initialize_token_embedding(self, model, tokenizer, target_token: str, source_token: str | None) -> None:
        if not source_token:
            return
        target_id = tokenizer.convert_tokens_to_ids(target_token)
        source_id = tokenizer.convert_tokens_to_ids(source_token)
        if target_id is None or source_id is None or target_id < 0 or source_id < 0:
            raise ValueError(f"Cannot initialize {target_token} from {source_token}.")
        with torch.no_grad():
            model.model.shared.weight[target_id] = model.model.shared.weight[source_id].clone()

    @staticmethod
    def language_token_id(tokenizer, family: str, language: str) -> int | None:
        if family == "mbart":
            return tokenizer.lang_code_to_id[language]
        if family == "m2m100":
            return tokenizer.get_lang_id(language)
        return tokenizer.convert_tokens_to_ids(language)

    @staticmethod
    def count_parameters(model) -> tuple[int, int]:
        trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
        total = sum(parameter.numel() for parameter in model.parameters())
        return trainable, total

    @staticmethod
    def _dtype(config: ModelConfig):
        return getattr(torch, config.torch_dtype)
