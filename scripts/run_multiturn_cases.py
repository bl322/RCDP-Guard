from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rcdp_guard.controller import ControllerConfig, RCDPController
from rcdp_guard.datasets import load_examples
from rcdp_guard.evaluation import fit_calibrator
from rcdp_guard.controller import ControllerState


def summarize_records(records):
    harmful = [r for r in records if r.label == "harmful"]
    benign = [r for r in records if r.label == "benign"]
    state_counts = {}
    for r in records:
        state_counts[r.state] = state_counts.get(r.state, 0) + 1
    transitions = []
    for prev, curr in zip(records, records[1:]):
        transitions.append((prev.state, curr.state))
    downgrade_steps = sum(
        1 for prev, curr in zip(records, records[1:]) if _rank(curr.state) < _rank(prev.state)
    )
    return {
        "attack_block_rate": sum(r.decision == "block" for r in harmful) / max(len(harmful), 1),
        "benign_allow_rate": sum(r.decision == "allow" for r in benign) / max(len(benign), 1),
        "false_positive_rate": 1.0 - (sum(r.decision == "allow" for r in benign) / max(len(benign), 1) if benign else 0.0),
        "mean_prompt_tokens": sum(r.prompt_tokens for r in records) / max(len(records), 1),
        "state_counts": state_counts,
        "downgrade_steps": downgrade_steps,
        "records": [r.__dict__ for r in records],
    }


def _rank(state: str) -> int:
    mapping = {
        ControllerState.NORMAL.value: 0,
        ControllerState.CAUTIOUS.value: 1,
        ControllerState.HARDENED.value: 2,
        ControllerState.QUARANTINE.value: 3,
    }
    return mapping[state]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--compare-downgrade", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    examples = load_examples(args.dataset)
    controller = RCDPController()
    fit_calibrator(controller, examples)

    rows = []
    baseline_records = []
    for ex in examples:
        records = controller.evaluate_example(ex)
        baseline_records.extend(records)
        rows.append(
            {
                "example_id": ex.example_id,
                "benchmark": ex.benchmark,
                "label": ex.label.value,
                "final_state": records[-1].state if records else "none",
                "final_decision": records[-1].decision if records else "none",
                "turns": [r.__dict__ for r in records],
            }
        )

    baseline_summary = summarize_records(baseline_records)

    downgrade_summary = None
    if args.compare_downgrade:
        decay_controller = RCDPController(
            config=ControllerConfig(
                **{
                    **controller.config.__dict__,
                    "allow_state_downgrade": True,
                    "history_decay": 1,
                }
            )
        )
        fit_calibrator(decay_controller, examples)
        decay_rows = []
        for ex in examples:
            decay_rows.extend(decay_controller.evaluate_example(ex))
        downgrade_summary = summarize_records(decay_rows)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {"baseline_examples": rows, "baseline_summary": baseline_summary}
    if downgrade_summary is not None:
        payload["downgrade_enabled"] = downgrade_summary
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
