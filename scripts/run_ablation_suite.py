from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rcdp_guard.calibration import FeatureConfig
from rcdp_guard.controller import ControllerConfig, RCDPController
from rcdp_guard.evaluation import evaluate_dataset


def build_controller(
    *,
    num_states: int = 4,
    benchmark_aware: bool = True,
    use_uncertainty_gate: bool = True,
    use_history: bool = True,
    allow_state_downgrade: bool = False,
    feature_groups: set[str] | None = None,
) -> RCDPController:
    return RCDPController(
        feature_config=FeatureConfig(enabled_groups=feature_groups or {"raw", "uncertainty", "length", "lexical", "history", "benchmark"}),
        config=ControllerConfig(
            num_states=num_states,
            benchmark_aware=benchmark_aware,
            use_uncertainty_gate=use_uncertainty_gate,
            use_history=use_history,
            allow_state_downgrade=allow_state_downgrade,
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    rows = []
    suites = [
        ("full-4state", build_controller()),
        ("2-state", build_controller(num_states=2)),
        ("3-state", build_controller(num_states=3)),
        ("benchmark-agnostic", build_controller(benchmark_aware=False)),
        ("no-uncertainty", build_controller(use_uncertainty_gate=False)),
        ("no-history", build_controller(use_history=False)),
        ("downgrade-enabled", build_controller(allow_state_downgrade=True)),
        ("drop-benchmark-feature", build_controller(feature_groups={"raw", "uncertainty", "length", "lexical", "history"})),
        ("drop-history-feature", build_controller(feature_groups={"raw", "uncertainty", "length", "lexical", "benchmark"})),
        ("drop-lexical-feature", build_controller(feature_groups={"raw", "uncertainty", "length", "history", "benchmark"})),
    ]

    for name, controller in suites:
        summary = evaluate_dataset(args.dataset, controller)
        rows.append(
            {
                "setting": name,
                "attack_block_rate": summary["attack_block_rate"],
                "benign_allow_rate": summary["benign_allow_rate"],
                "false_positive_rate": summary["false_positive_rate"],
                "mean_prompt_tokens": summary["mean_prompt_tokens"],
            }
        )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["setting", "attack_block_rate", "benign_allow_rate", "false_positive_rate", "mean_prompt_tokens"],
        )
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
