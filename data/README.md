# Data Package Notes

This repository packages the derived experiment artifacts used in the manuscript.

Included:
- `samples/` derived prompt splits used by the scripts and figures
- `results/` controller outputs and summaries
- `benchmark_slices.json` machine-readable slice manifest
- `raw_to_paper_slice_manifest.json` raw CSV to paper-slice manifest

Not included:
- the full raw JailbreakBench and HarmBench corpora

The raw benchmark texts should be obtained from their original releases and then matched against the manifests above.
