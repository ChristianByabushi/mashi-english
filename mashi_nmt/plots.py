from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


COLORS = {
    "mbart": "#E07B54",
    "m2m100": "#5B8DB8",
    "nllb_full": "#6BAE75",
    "nllb_lora": "#9B6BB5",
    "mashi": "#E07B54",
    "english": "#5B8DB8",
}


class PlotService:
    def sentence_lengths(self, source_lengths: list[int], target_lengths: list[int], output_path: Path | None = None) -> None:
        source = [length for length in source_lengths if length < 100]
        target = [length for length in target_lengths if length < 100]
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        axes[0].hist(source, bins=50, color=COLORS["mashi"], alpha=0.8, edgecolor="white")
        axes[0].axvline(np.mean(source), color="black", linestyle="--", label=f"Mean: {np.mean(source):.1f}")
        axes[0].set_xlabel("Number of words")
        axes[0].set_ylabel("Count")
        axes[0].legend()
        axes[1].hist(target, bins=50, color=COLORS["english"], alpha=0.8, edgecolor="white")
        axes[1].axvline(np.mean(target), color="black", linestyle="--", label=f"Mean: {np.mean(target):.1f}")
        axes[1].set_xlabel("Number of words")
        axes[1].legend()
        self._finish(fig, output_path)

    def training_curves(self, histories: dict[str, dict], output_path: Path | None = None) -> None:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        for name, history in histories.items():
            epochs = range(1, len(history.get("train_loss", [])) + 1)
            axes[0].plot(epochs, history.get("train_loss", []), label=name, linewidth=2)
            axes[1].plot(epochs, history.get("val_loss", []), label=name, linewidth=2)
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Training loss")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Validation loss")
        axes[0].legend()
        axes[1].legend()
        self._finish(fig, output_path)

    def score_comparison(self, results: dict[str, dict], output_path: Path | None = None) -> None:
        names = list(results.keys())
        bleu = [results[name]["mashi_to_english"]["bleu"] for name in names]
        chrf = [results[name]["mashi_to_english"]["chrf"] for name in names]
        x = np.arange(len(names))
        fig, ax = plt.subplots(figsize=(10, 5))
        width = 0.35
        ax.bar(x - width / 2, bleu, width, label="BLEU", color="#5B8DB8")
        ax.bar(x + width / 2, chrf, width, label="chrF", color="#6BAE75")
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=25, ha="right")
        ax.set_ylabel("Score")
        ax.legend()
        self._finish(fig, output_path)

    def length_vs_bleu(self, frame, output_path: Path | None = None) -> None:
        fig, ax = plt.subplots(figsize=(5, 4))
        x = frame["source_length"].to_numpy()
        y = frame["bleu"].to_numpy()
        ax.scatter(x, y, alpha=0.25, s=8, color=COLORS["nllb_full"])
        if len(x) > 1:
            trend = np.poly1d(np.polyfit(x, y, 1))
            sorted_x = np.sort(x)
            ax.plot(sorted_x, trend(sorted_x), color="#333333", linestyle="--", linewidth=1.5)
        ax.set_xlabel("Source sentence length")
        ax.set_ylabel("Sentence-level BLEU")
        ax.grid(True, linestyle="--", alpha=0.6)
        self._finish(fig, output_path)

    def _finish(self, fig, output_path: Path | None) -> None:
        fig.tight_layout()
        if output_path:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(output_path, dpi=300, bbox_inches="tight")
            plt.close(fig)
        else:
            plt.show()
