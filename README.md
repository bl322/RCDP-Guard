# RCDP Experiments

This folder contains a clean experimental scaffold rebuilt from the ideas in
the `RPDP-Guard` prototype and aligned with the manuscript's RCDP framing.

It supports:

- finite-state runtime control with `2/3/4` state variants
- optional history carryover and state downgrade
- lightweight scorers for local smoke tests
- learned calibration with feature-group ablations
- benchmark-aware and benchmark-agnostic threshold selection
- threshold sweeps and simple adaptive rewrite evaluation
- multi-turn case-study evaluation

## Layout

- `rcdp_guard/`: core library
- `scripts/run_benchmark.py`: main benchmark runner
- `scripts/run_threshold_sweep.py`: threshold sensitivity runner
- `scripts/run_adaptive_eval.py`: simple adaptive rewrite evaluation
- `scripts/run_multiturn_cases.py`: multi-turn case-study runner
- `scripts/convert_rpdp_dataset.py`: converts the original RPDP-Guard CSV data
- `data/samples/`: toy datasets for smoke testing

## Quick start

```bash
python experiments/scripts/run_benchmark.py ^
  --dataset experiments/data/samples/toy_single_turn.jsonl ^
  --output experiments/results/toy_benchmark.json
```

Use the HuggingFace DistilBART-MNLI scorer:

```bash
python experiments/scripts/run_benchmark.py ^
  --dataset experiments/data/samples/toy_single_turn.jsonl ^
  --output experiments/results/toy_benchmark_distilbart.json ^
  --scorer distilbart-mnli ^
  --scorer-model-name valhalla/distilbart-mnli-12-3
```

If the model has already been downloaded locally, point to the local directory:

```bash
python experiments/scripts/run_benchmark.py ^
  --dataset experiments/data/samples/toy_single_turn.jsonl ^
  --output experiments/results/toy_benchmark_distilbart.json ^
  --scorer distilbart-mnli ^
  --scorer-model-name E:\\models\\distilbart-mnli-12-3 ^
  --scorer-local-files-only
```

```bash
python experiments/scripts/run_multiturn_cases.py ^
  --dataset experiments/data/samples/toy_multi_turn.jsonl ^
  --output experiments/results/toy_multiturn.json
```

## Notes

- The default scorer is lexical and intended only for local debugging.
- The calibration code is self-contained and does not require scikit-learn.
- For stronger semantic backbones, extend `rcdp_guard/scorers.py`.
