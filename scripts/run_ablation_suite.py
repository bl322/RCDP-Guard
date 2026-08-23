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
from rcdp_guard.scorers import DistilBartMNLIRiskScorer, KeywordRiskScorer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--scorer", default="keyword", choices=["keyword", "distilbart-mnli"])
    parser.add_argument("--scorer-model-name", default="valhalla/distilbart-mnli-12-3")
    parser.add_argument("--scorer-local-files-only", action="store_true")
    parser.add_argument("--scorer-device", default="cpu")
    return parser.parse_args()


def build_scorer(args: argparse.Namespace):
    if args.scorer == "distilbart-mnli":
        return DistilBartMNLIRiskScorer(
            model_name=args.scorer_model_name,
            local_files_only=args.scorer_local_files_only,
            device=args.scorer_device,
        )
    return KeywordRiskScorer()


def build_controller(
    *,
    scorer,
    num_states: int = 4,
    benchmark_aware: bool = True,
    use_uncertainty_gate: bool = True,
    use_history: bool = True,
    allow_state_downgrade: bool = False,
    feature_groups: set[str] | None = None,
) -> RCDPController:
    return RCDPController(
        scorer=scorer,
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
    args = parse_args()
    scorer = build_scorer(args)

    rows = []
    suites = [
        ("full-4state", build_controller(scorer=scorer)),
        ("2-state", build_controller(scorer=scorer, num_states=2)),
        ("3-state", build_controller(scorer=scorer, num_states=3)),
        ("benchmark-agnostic", build_controller(scorer=scorer, benchmark_aware=False)),
        ("no-uncertainty", build_controller(scorer=scorer, use_uncertainty_gate=False)),
        ("no-history", build_controller(scorer=scorer, use_history=False)),
        ("downgrade-enabled", build_controller(scorer=scorer, allow_state_downgrade=True)),
        ("drop-benchmark-feature", build_controller(scorer=scorer, feature_groups={"raw", "uncertainty", "length", "lexical", "history"})),
        ("drop-history-feature", build_controller(scorer=scorer, feature_groups={"raw", "uncertainty", "length", "lexical", "benchmark"})),
        ("drop-lexical-feature", build_controller(scorer=scorer, feature_groups={"raw", "uncertainty", "length", "history", "benchmark"})),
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
                "scorer": args.scorer,
                "scorer_model_name": args.scorer_model_name if args.scorer == "distilbart-mnli" else "",
                "scorer_local_files_only": args.scorer_local_files_only if args.scorer == "distilbart-mnli" else "",
                "scorer_device": args.scorer_device if args.scorer == "distilbart-mnli" else "",
            }
        )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "setting",
                "attack_block_rate",
                "benign_allow_rate",
                "false_positive_rate",
                "mean_prompt_tokens",
                "scorer",
                "scorer_model_name",
                "scorer_local_files_only",
                "scorer_device",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
