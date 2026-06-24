from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rcdp_guard.controller import RCDPController
from rcdp_guard.datasets import load_examples
from rcdp_guard.evaluation import fit_calibrator


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    examples = load_examples(args.dataset)
    controller = RCDPController()
    fit_calibrator(controller, examples)

    rows = []
    for ex in examples:
        records = controller.evaluate_example(ex)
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

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(rows, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
