# GAA-Gas-Separation-Upper-Bounds

Processed upper-bound benchmark tables and post-extraction fitting code accompanying:

**An autonomous multimodal agent for reconstructing the evolving upper bounds of membrane gas separation**  
Zihang Zhao, Xinchen Xiang, Huaxiang Li, Shengfu Chen, Lin Zhang\*, Weihong Xing\*

Live web interface for interactive testing: <https://gaa.zjumembrane.cn>

## Repository contents

```text
data/
  frontier_2026_49pts.csv                 # Verified 2026 Pareto frontier coordinates (20 CO2/CH4, 14 CO2/N2, 15 O2/N2)
  frontier_2008_polymer_46pts.csv         # Cleaned <=2008 pure-gas polymer validation frontier points (11, 9, 26)
  milestone_bounds_summary.csv            # Cumulative fixed-slope and free-slope milestone bounds through 2026
  pure_gas_polymer_benchmarks_2026.csv    # Same-scope pure-gas homogeneous polymer benchmarks vs. 2008/2015/2019
  exclusion_summary.csv                   # Record-level curation and exclusion ledger (32,856 extracted -> 12,161 eligible)
  paired_pure_vs_mixed_summary.csv        # Paired same-membrane pure-gas vs. mixed-gas statistics (478 membranes, 198 DOIs)
  uncertainty_and_sensitivity_summary.csv # Quantile bounds, DOI-cluster bootstrap CIs, error propagation, and scope sensitivity

scripts/
  analyze_upper_bounds.py                 # Recomputes fixed- and free-slope bounds from data/*.csv and cross-checks benchmarks
```

## Usage

Install the Python dependencies (Python 3.9+):

```bash
pip install -r requirements.txt
```

Run the verification script from the repository root:

```bash
python scripts/analyze_upper_bounds.py
```

To also save a three-panel log-log upper-bound check figure (`figures_check/upper_bounds_verification.png`):

```bash
python scripts/analyze_upper_bounds.py --plot
```

## Data and code availability

This repository distributes the processed benchmark and Pareto-frontier tables alongside the post-extraction upper-bound fitting and verification script so that all reported upper-bound correlations and ratios against Robeson (2008), Swaidan et al. (2015), and Comesaña-Gándara et al. (2019) can be independently checked.

The core GAA multi-agent platform source code and the complete multi-project extraction database are proprietary assets of the research group and are not publicly distributed here. Interactive access to the platform is provided at <https://gaa.zjumembrane.cn>, and the full curated dataset is available from the corresponding author upon reasonable request.

## License

MIT License (see `LICENSE`).
