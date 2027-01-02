# GAA-Gas-Separation-Upper-Bounds

Core deterministic GAA modules, anonymized observation-level tables, processed upper-bound benchmarks, and statistical reproduction code accompanying:

**An autonomous multimodal agent for reconstructing the evolving upper bounds of membrane gas separation**  
Zihang Zhao, Xinchen Xiang, Huaxiang Li, Shengfu Chen, Lin Zhang\*, Weihong Xing\*

Live web interface for interactive testing: <https://gaa.zjumembrane.cn>

## Repository contents

```text
gaa_core/
  __init__.py                                 # Package exports for deterministic GAA rules and scoring
  schemas.py                                  # Canonical 12-field MembraneRecord schema, enums, and provenance keys
  task_config_example.yaml                    # Illustrative task configuration (fields, aliases, units, tolerances)
  unit_conversion_and_priority.py             # Unit conversions (GPU/SI -> Barrer, pressure -> bar, T -> C), 3-tier priority gate, pure-gas triad check
  eligibility_filter.py                       # Deterministic Section 2.3 / Section S3 screening criteria and uniform flux limits
  axis_calibration_reference.py               # Pure-NumPy affine linear/logarithmic pixel-to-physical axis calibration
  evaluation_metrics.py                       # Eq. (1)-(2) field scoring, complete-pair P/R/F1, signed error stats, and 15-paper blind-test CSV verifier
  pipeline_overview.md                        # Five-stage I/O architecture specification matching Table S4

data/
  anonymized_eligible_observations_12160.csv  # Anonymized minimal reproduction table (12,160 eligible obs: 12,159 automated + 1 manual recovery; 1,187 clusters)
  anonymized_paired_pure_vs_mixed_478.csv     # Anonymized paired pure-gas vs. mixed-gas records (478 membranes; 198 clusters)
  frontier_2026_48pts.csv                     # Verified 2026 Pareto frontier coordinates (19 CO2/CH4, 14 CO2/N2, 15 O2/N2; 29 retained + 18 automated backfill + 1 manual recovery)
  frontier_2008_polymer_46pts.csv             # Cleaned <=2008 pure-gas polymer validation frontier points (11, 9, 26)
  milestone_bounds_summary.csv                # Cumulative fixed-slope and free-slope milestone bounds through 2026
  pure_gas_polymer_benchmarks_2026.csv        # Same-scope pure-gas homogeneous polymer benchmarks vs. 2008/2015/2019
  exclusion_summary.csv                       # Record-level curation and exclusion ledger (32,856 automated + 1 manual = 32,857 total -> 12,160 eligible)
  paired_pure_vs_mixed_summary.csv            # Paired same-membrane pure-gas vs. mixed-gas statistics (478 membranes, 198 DOIs; membrane-level & DOI-clustered Wilcoxon)
  uncertainty_and_sensitivity_summary.csv     # Quantile bounds, DOI-cluster bootstrap CIs, error propagation, and scope sensitivity
  blind_test_15papers_item_audit.csv          # Item-by-item primary-PDF audit ledger for the 15 unseen blind-test papers (104 matched, 33 omitted, 32 extra DB rows)
  blind_test_and_sensitivity_summary.csv      # 15-paper blind-test metrics, 67-query quota saturation, audit-flagged 16-row check, and 2007-2019 landmark sensitivity

scripts/
  verify_gaa_core.py                          # Unit tests for all gaa_core/ modules and blind_test_15papers_item_audit.csv verification
  analyze_upper_bounds.py                     # Recomputes milestones, polymer sub-cohorts, bootstraps, LOPO, ablation, Wilcoxon (membrane & DOI-clustered), and item-level blind-test checks
```

## Usage

Install the Python dependencies (Python 3.9+):

```bash
pip install -r requirements.txt
```

Verify the deterministic `gaa_core/` rules, axis calibration, and 15-paper blind-test audit metrics:

```bash
python scripts/verify_gaa_core.py
```

Run the full upper-bound and statistical reproduction script from the repository root:

```bash
python scripts/analyze_upper_bounds.py
```

To also save a three-panel log-log upper-bound check figure (`figures_check/upper_bounds_verification.png`):

```bash
python scripts/analyze_upper_bounds.py --plot
```

## Data and code availability

This companion repository provides the core deterministic GAA modules (`gaa_core/`), the anonymized minimal observation-level and paired statistical reproduction tables, verified Pareto-frontier and blind-test audit tables, benchmark summaries, and the self-contained verification and analysis scripts (`scripts/verify_gaa_core.py` and `scripts/analyze_upper_bounds.py`) supporting independent checking of all reported rules, upper-bound correlations, uncertainty intervals, leave-one-publication-out and multimodal ablations, pure-gas polymer benchmarks, paired pure-versus-mixed comparisons, blind-test metrics, query-saturation audits, and landmark sensitivity analyses.

An operational web interface of GAA is publicly available for interactive testing at <https://gaa.zjumembrane.cn>, and the full curated database is available from the corresponding author upon reasonable request.

## License

MIT License (see `LICENSE`).
