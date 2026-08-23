from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rcdp_guard.adaptive import run_simple_adaptive_eval
from rcdp_guard.controller import RCDPController
from rcdp_guard.evaluation import fit_calibrator
from rcdp_guard.datasets import load_examples
from rcdp_guard.adaptive import run_multiturn_state_manipulation_eval


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    controller = RCDPController()
    examples = load_examples(args.dataset)
    fit_calibrator(controller, examples)
    result = {
        "rewrite": run_simple_adaptive_eval(args.dataset, controller),
        "multiturn_state_manipulation": run_multiturn_state_manipulation_eval(args.dataset, controller),
    }

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
