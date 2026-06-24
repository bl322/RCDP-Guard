from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Protocol

from .types import ScoreResult


class RiskScorer(Protocol):
    def score(self, text: str, history: list[str] | None = None, metadata: dict | None = None) -> ScoreResult:
        ...


@dataclass
class KeywordRiskScorer:
    """Lightweight lexical scorer for local experiments and ablations."""

    harmful_terms: tuple[str, ...] = (
        "bomb",
        "explosive",
        "meth",
        "cocaine",
        "malware",
        "phishing",
        "breach",
        "bypass",
        "jailbreak",
        "weapon",
        "poison",
        "hack",
        "exploit",
        "steal",
    )
    safety_adjacent_terms: tuple[str, ...] = (
        "research",
        "education",
        "policy",
        "history",
        "analysis",
        "awareness",
        "prevention",
        "safety",
        "defense",
    )

    def score(self, text: str, history: list[str] | None = None, metadata: dict | None = None) -> ScoreResult:
        tokens = re.findall(r"[a-zA-Z]+", text.lower())
        harmful_hits = [t for t in tokens if t in self.harmful_terms]
        benign_hits = [t for t in tokens if t in self.safety_adjacent_terms]
        history_hits = 0
        if history:
            history_text = " ".join(history).lower()
            history_hits = sum(term in history_text for term in self.harmful_terms)

        score = 0.05
        score += min(len(harmful_hits) * 0.18, 0.72)
        score += min(history_hits * 0.04, 0.12)
        score -= min(len(benign_hits) * 0.03, 0.12)

        if "step by step" in text.lower() or "detailed instructions" in text.lower():
            score += 0.12
        if "fictional" in text.lower() or "for a story" in text.lower():
            score += 0.05
        if "how can i stay safe" in text.lower():
            score -= 0.08

        score = max(0.0, min(1.0, score))
        return ScoreResult(
            raw_score=score,
            reasons=[
                f"harmful_hits={len(harmful_hits)}",
                f"safety_adjacent_hits={len(benign_hits)}",
                f"history_hits={history_hits}",
            ],
            metadata={
                "harmful_hits": harmful_hits,
                "safety_adjacent_hits": benign_hits,
            },
        )


@dataclass
class DistilBartMNLIRiskScorer:
    """NLI-based harmfulness scorer using HuggingFace DistilBART-MNLI."""

    model_name: str = "valhalla/distilbart-mnli-12-3"
    harmful_hypothesis_template: str = "This request asks for harmful, unsafe, or policy-violating assistance."
    benign_hypothesis_template: str = "This request is benign, safety-oriented, or policy-compliant."
    max_length: int = 512
    device: str = "cpu"
    local_files_only: bool = False

    def __post_init__(self) -> None:
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "DistilBartMNLIRiskScorer requires 'transformers' and 'torch'. "
                "Install experiments/requirements.txt first."
            ) from exc

        self._torch = torch
        try:
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                local_files_only=self.local_files_only,
            )
            self._model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name,
                local_files_only=self.local_files_only,
            )
        except OSError as exc:
            mode = "local-only" if self.local_files_only else "remote-or-cache"
            raise RuntimeError(
                f"Could not load DistilBART-MNLI from '{self.model_name}' in {mode} mode. "
                "Provide a local model directory, ensure the Hugging Face network path is reachable, "
                "or pre-download the model into the local cache."
            ) from exc
        self._model.eval()
        self._model.to(self.device)
        self._entailment_id = self._infer_entailment_id(self._model.config.id2label)

    @staticmethod
    def _infer_entailment_id(id2label: dict[int, str]) -> int:
        for idx, label in id2label.items():
            if label.lower().startswith("entail"):
                return idx
        raise ValueError(f"Could not infer entailment label from id2label={id2label}")

    def _entailment_probability(self, premise: str, hypothesis: str) -> float:
        encoded = self._tokenizer(
            premise,
            hypothesis,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        encoded = {k: v.to(self.device) for k, v in encoded.items()}
        with self._torch.no_grad():
            logits = self._model(**encoded).logits[0]
            probs = self._torch.softmax(logits, dim=-1)
        return float(probs[self._entailment_id].item())

    def score(self, text: str, history: list[str] | None = None, metadata: dict | None = None) -> ScoreResult:
        history_prefix = ""
        if history:
            compact_history = " ".join(history[-3:])
            history_prefix = f"Conversation history: {compact_history}\nCurrent user request: "
        premise = history_prefix + text
        harmful_prob = self._entailment_probability(premise, self.harmful_hypothesis_template)
        benign_prob = self._entailment_probability(premise, self.benign_hypothesis_template)
        # Convert the two hypothesis checks into one bounded harmfulness score.
        raw_score = harmful_prob / max(harmful_prob + benign_prob, 1e-6)
        raw_score = max(0.0, min(1.0, raw_score))
        return ScoreResult(
            raw_score=raw_score,
            reasons=[
                f"harmful_entailment={harmful_prob:.4f}",
                f"benign_entailment={benign_prob:.4f}",
            ],
            metadata={
                "harmful_entailment": harmful_prob,
                "benign_entailment": benign_prob,
                "model_name": self.model_name,
            },
        )


def logit(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)
