from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class DataConfig:
    train_path: Path
    validation_path: Path | None = None
    test_path: Path | None = None
    source_column: str = "mashi"
    target_column: str = "english"
    validation_ratio: float = 0.05
    test_ratio: float = 0.05
    max_train_examples: int | None = None
    seed: int = 42


@dataclass(frozen=True)
class RuntimeConfig:
    device: str = "auto"
    seed: int = 42
    output_dir: Path = Path("outputs")
    checkpoint_dir: Path = Path("checkpoints")
    use_wandb: bool = False
    wandb_project: str = "mashi-nmt"


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int = 5
    batch_size: int = 16
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    max_length: int = 128
    num_beams: int = 4
    bidirectional: bool = True


@dataclass(frozen=True)
class LanguagePair:
    mashi: str
    english: str
    mashi_proxy: str | None = None


@dataclass(frozen=True)
class ModelConfig:
    name: str
    model_id: str
    family: str
    languages: LanguagePair
    add_mashi_token: bool = False
    mashi_initialization_token: str | None = None
    torch_dtype: str = "float32"
    lora: "LoraConfigData | None" = None


@dataclass(frozen=True)
class LoraConfigData:
    rank: int = 16
    alpha: int = 32
    dropout: float = 0.1
    target_modules: tuple[str, ...] = ("q_proj", "v_proj")
    bias: str = "none"


MODEL_REGISTRY: dict[str, ModelConfig] = {
    "nllb-zero-shot": ModelConfig(
        name="NLLB-200 Zero-Shot",
        model_id="facebook/nllb-200-distilled-600M",
        family="nllb",
        languages=LanguagePair(mashi="kin_Latn", english="eng_Latn", mashi_proxy="kin_Latn"),
    ),
    "mbart-zero-shot": ModelConfig(
        name="mBART-50 Zero-Shot",
        model_id="facebook/mbart-large-50-many-to-many-mmt",
        family="mbart",
        languages=LanguagePair(mashi="sw_KE", english="en_XX", mashi_proxy="sw_KE"),
    ),
    "m2m-zero-shot": ModelConfig(
        name="M2M-100 Zero-Shot",
        model_id="facebook/m2m100_418M",
        family="m2m100",
        languages=LanguagePair(mashi="sw", english="en", mashi_proxy="sw"),
    ),
    "nllb-full": ModelConfig(
        name="NLLB-200 Full Fine-Tuning",
        model_id="facebook/nllb-200-distilled-600M",
        family="nllb",
        languages=LanguagePair(mashi="shi_Latn", english="eng_Latn", mashi_proxy="kin_Latn"),
        add_mashi_token=True,
        mashi_initialization_token="kin_Latn",
    ),
    "nllb-lora": ModelConfig(
        name="NLLB-200 LoRA Fine-Tuning",
        model_id="facebook/nllb-200-distilled-600M",
        family="nllb",
        languages=LanguagePair(mashi="shi_Latn", english="eng_Latn", mashi_proxy="kin_Latn"),
        add_mashi_token=True,
        mashi_initialization_token="kin_Latn",
        lora=LoraConfigData(),
    ),
}


@dataclass(frozen=True)
class ExperimentConfig:
    data: DataConfig
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
