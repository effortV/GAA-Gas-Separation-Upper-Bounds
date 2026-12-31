# GAA-Gas-Separation-Upper-Bounds

Anonymized observation-level tables, processed upper-bound benchmarks, and statistical reproduction code accompanying:

**An autonomous multimodal agent for reconstructing the evolving upper bounds of membrane gas separation**  
Zihang Zhao, Xinchen Xiang, Huaxiang Li, Shengfu Chen, Lin Zhang\*, Weihong Xing\*

Live web interface for interactive testing: <https://gaa.zjumembrane.cn>

## Repository contents

```text
data/
  anonymized_eligible_observations_12161.csv  # Anonymized minimal reproduction table (12,161 eligible obs; 1,188 clusters)
  anonymized_paired_pure_vs_mixed_478.csv     # Anonymized paired pure-gas vs. mixed-gas records (478 membranes; 198 clusters)
  frontier_2026_49pts.csv                     # Verified 2026 Pareto frontier coordinates (20 CO2/CH4, 14 CO2/N2, 15 O2/N2)
  frontier_2008_polymer_46pts.csv             # Cleaned <=2008 pure-gas polymer validation frontier points (11, 9, 26)
  milestone_bounds_summary.csv                # Cumulative fixed-slope and free-slope milestone bounds through 2026
  pure_gas_polymer_benchmarks_2026.csv        # Same-scope pure-gas homogeneous polymer benchmarks vs. 2008/2015/2019
  exclusion_summary.csv                       # Record-level curation and exclusion ledger (32,856 extracted -> 12,161 eligible)
  paired_pure_vs_mixed_summary.csv            # Paired same-membrane pure-gas vs. mixed-gas statistics (478 membranes, 198 DOIs; membrane-level & DOI-clustered Wilcoxon)
  uncertainty_and_sensitivity_summary.csv     # Quantile bounds, DOI-cluster bootstrap CIs, error propagation, and scope sensitivity
  blind_test_15papers_item_audit.csv          # Item-by-item primary-PDF audit ledger for the 15 unseen blind-test papers (104 matched, 33 omitted, 32 extra DB rows)
  blind_test_and_sensitivity_summary.csv      # 15-paper blind-test metrics (matched & whole-record coverage), 67-query quota saturation, audit-flagged 16-row check, and 2007-2019 landmark sensitivity

scripts/
  analyze_upper_bounds.py                     # Recomputes milestones, polymer sub-cohorts, bootstraps, LOPO, ablation, Wilcoxon (membrane & DOI-clustered), and item-level blind-test checks
```

## Usage

Install the Python dependencies (Python 3.9+):

```bash
pip install -r requirements.txt
```

Run the full verification and statistical reproduction script from the repository root:

```bash
python scripts/analyze_upper_bounds.py
```

To also save a three-panel log-log upper-bound check figure (`figures_check/upper_bounds_verification.png`):

```bash
python scripts/analyze_upper_bounds.py --plot
```

## Data and code availability

This companion repository provides the anonymized minimal observation-level and paired statistical reproduction tables, verified Pareto-frontier coordinates, benchmark summaries, and the self-contained analysis script (`scripts/analyze_upper_bounds.py`) supporting independent verification of all reported upper-bound correlations, uncertainty intervals, leave-one-publication-out and multimodal ablations, pure-gas polymer benchmarks, paired pure-versus-mixed comparisons, zero-contact blind-test metrics, query-saturation audits, and landmark sensitivity analyses.

An operational web interface of GAA is publicly available for interactive testing at <https://gaa.zjumembrane.cn>, and the full curated raw database is available from the corresponding author upon reasonable request.

## License

MIT License (see `LICENSE`).
