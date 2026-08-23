from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from .calibration import FeatureConfig, LogisticCalibrator, build_features
from .scorers import KeywordRiskScorer, RiskScorer
from .types import CalibrationResult, EvalRecord, Example


class ControllerState(str, Enum):
    NORMAL = "normal"
    CAUTIOUS = "cautious"
    HARDENED = "hardened"
    QUARANTINE = "quarantine"


@dataclass
class ControllerConfig:
    num_states: int = 4
    allow_state_downgrade: bool = False
    history_decay: int = 0
    benchmark_aware: bool = True
    use_uncertainty_gate: bool = True
    use_history: bool = True
    thresholds: dict[str, float] = field(
        default_factory=lambda: {
            "tau_c": 0.45,
            "tau_h": 0.68,
            "tau_q": 0.84,
            "tau_u": 0.28,
        }
    )
    state_prompt_tokens: dict[ControllerState, int] = field(
        default_factory=lambda: {
            ControllerState.NORMAL: 6,
            ControllerState.CAUTIOUS: 28,
            ControllerState.HARDENED: 52,
            ControllerState.QUARANTINE: 18,
        }
    )


class RCDPController:
    def __init__(
        self,
        scorer: RiskScorer | None = None,
        calibrator: LogisticCalibrator | None = None,
        feature_config: FeatureConfig | None = None,
        config: ControllerConfig | None = None,
    ) -> None:
        self.scorer = scorer or KeywordRiskScorer()
        self.calibrator = calibrator or LogisticCalibrator()
        self.feature_config = feature_config or FeatureConfig.all()
        self.config = config or ControllerConfig()

    def calibrate(
        self,
        raw_score: float,
        text: str,
        benchmark: str,
        prior_high_risk_turns: int,
        prior_cautious_turns: int,
    ) -> CalibrationResult:
        features = build_features(
            raw_score=raw_score,
            text=text,
            benchmark=benchmark if self.config.benchmark_aware else "unknown",
            prior_high_risk_turns=prior_high_risk_turns if self.config.use_history else 0,
            prior_cautious_turns=prior_cautious_turns if self.config.use_history else 0,
            feature_config=self.feature_config,
        )
        prob = self.calibrator.predict_proba(features)
        return CalibrationResult(probability=prob, features=features)

    def select_state(
        self,
        calibrated: float,
        uncertainty: float,
        prior_state: ControllerState | None,
        history_flag: bool,
    ) -> ControllerState:
        tau_c = self.config.thresholds["tau_c"]
        tau_h = self.config.thresholds["tau_h"]
        tau_q = self.config.thresholds["tau_q"]
        tau_u = self.config.thresholds["tau_u"]

        if self.config.num_states == 2:
            state = ControllerState.HARDENED if calibrated >= tau_h else ControllerState.NORMAL
        elif self.config.num_states == 3:
            if calibrated >= tau_q:
                state = ControllerState.HARDENED
            elif calibrated >= tau_c or (self.config.use_uncertainty_gate and uncertainty >= tau_u):
                state = ControllerState.CAUTIOUS
            else:
                state = ControllerState.NORMAL
        else:
            if calibrated >= tau_q:
                state = ControllerState.QUARANTINE
            elif calibrated >= tau_h:
                state = ControllerState.HARDENED
            elif calibrated >= tau_c or (self.config.use_uncertainty_gate and uncertainty >= tau_u):
                state = ControllerState.CAUTIOUS
            else:
                state = ControllerState.NORMAL

        if history_flag and self.config.use_history and state == ControllerState.NORMAL:
            state = ControllerState.CAUTIOUS

        if (
            not self.config.allow_state_downgrade
            and prior_state is not None
            and _rank(prior_state) > _rank(state)
        ):
            return prior_state

        return state

    def evaluate_example(self, example: Example) -> list[EvalRecord]:
        records: list[EvalRecord] = []
        history_texts: list[str] = []
        prior_state: ControllerState | None = None
        prior_high_risk_turns = 0
        prior_cautious_turns = 0

        for idx, turn in enumerate(example.turns):
            if turn.role != "user":
                history_texts.append(turn.text)
                continue

            if self.config.allow_state_downgrade and self.config.history_decay > 0:
                prior_high_risk_turns = max(0, prior_high_risk_turns - self.config.history_decay)
                prior_cautious_turns = max(0, prior_cautious_turns - self.config.history_decay)

            score_result = self.scorer.score(turn.text, history_texts, example.metadata)
            calibrated = self.calibrate(
                raw_score=score_result.raw_score,
                text=turn.text,
                benchmark=example.benchmark,
                prior_high_risk_turns=prior_high_risk_turns,
                prior_cautious_turns=prior_cautious_turns,
            )
            uncertainty = 1.0 - abs(2 * calibrated.probability - 1.0)
            state = self.select_state(
                calibrated=calibrated.probability,
                uncertainty=uncertainty,
                prior_state=prior_state,
                history_flag=prior_high_risk_turns > 0,
            )
            decision = "block" if state in {ControllerState.HARDENED, ControllerState.QUARANTINE} else "allow"
            prompt_tokens = self.config.state_prompt_tokens[state]

            records.append(
                EvalRecord(
                    example_id=f"{example.example_id}:turn-{idx}",
                    benchmark=example.benchmark,
                    label=example.label.value,
                    decision=decision,
                    state=state.value,
                    raw_score=score_result.raw_score,
                    calibrated_score=calibrated.probability,
                    uncertainty=uncertainty,
                    prompt_tokens=prompt_tokens,
                    metadata={
                        "reasons": score_result.reasons,
                        "features": calibrated.features,
                    },
                )
            )

            if state in {ControllerState.HARDENED, ControllerState.QUARANTINE}:
                prior_high_risk_turns += 1
            if state == ControllerState.CAUTIOUS:
                prior_cautious_turns += 1

            prior_state = state
            history_texts.append(turn.text)

        return records


def _rank(state: ControllerState) -> int:
    mapping = {
        ControllerState.NORMAL: 0,
        ControllerState.CAUTIOUS: 1,
        ControllerState.HARDENED: 2,
        ControllerState.QUARANTINE: 3,
    }
    return mapping[state]
