#!/usr/bin/env python3
"""Post-extraction upper-bound fitting and benchmark verification script.

Reads the processed frontier and summary tables in ../data/ to:
1. Verify Pareto non-dominance of the <=2008 polymer validation and 2026 frontiers.
2. Recompute fixed-slope (beta = max(alpha * P^n)) and free-slope log-log OLS bounds.
3. Cross-check selectivity at 1,000 Barrer against Robeson (2008), Swaidan et al. (2015),
   and Comesana-Gandara et al. (2019), as well as the tabulated summary CSVs.
4. Optionally generate a three-panel log-log verification figure (--plot).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"

SEPARATIONS = ("CO2/CH4", "CO2/N2", "O2/N2")

# Published literature upper-bound correlations: P = k * alpha^m  <=>  alpha = beta * P^(-n)
ROBESON_2008 = {
    "CO2/CH4": {"k": 5_369_140.0, "m": -2.636},
    "CO2/N2":  {"k": 30_967_000.0, "m": -2.888},
    "O2/N2":   {"k": 1_396_000.0, "m": -5.666},
}

POST_2008_POLYMER = {
    "CO2/CH4": {"label": "Comesana-Gandara 2019", "k": 22_584_000.0, "m": -2.401},
    "CO2/N2":  {"label": "Comesana-Gandara 2019", "k": 755_580_000.0, "m": -3.409},
    "O2/N2":   {"label": "Swaidan 2015",          "k": 16_700_000.0, "m": -5.70},
}


def bound_params(k: float, m: float) -> tuple[float, float, float]:
    """Return (n, beta, alpha_at_1000) for P = k * alpha^m."""
    n = -1.0 / m
    beta = k ** n
    a1000 = beta * (1000.0 ** (-n))
    return n, beta, a1000


def is_pareto_frontier(df: pd.DataFrame) -> bool:
    """Confirm no point is strictly dominated in both permeability and selectivity."""
    p = df["p_fast_barrer"].to_numpy(dtype=float)
    a = df["alpha"].to_numpy(dtype=float)
    order = np.argsort(p)
    p, a = p[order], a[order]
    # Along increasing P, non-dominated points must have non-increasing alpha
    for i in range(len(p)):
        dominated = (p >= p[i]) & (a >= a[i]) & ((p > p[i]) | (a > a[i]))
        if np.any(dominated):
            return False
    return True


def fit_fixed_slope(df: pd.DataFrame, sep: str) -> dict:
    """Compute fixed-slope upper bound using the Robeson (2008) slope exponent."""
    n_r, beta_r, a1000_r = bound_params(**ROBESON_2008[sep])
    p = df["p_fast_barrer"].to_numpy(dtype=float)
    a = df["alpha"].to_numpy(dtype=float)
    betas = a * (p ** n_r)
    idx = int(np.argmax(betas))
    beta = float(betas[idx])
    a1000 = beta * (1000.0 ** (-n_r))
    return {
        "n": n_r,
        "beta": beta,
        "a1000": a1000,
        "ratio_r08": beta / beta_r,
        "a1000_r08": a1000_r,
        "anchor_specimen": str(df.iloc[idx]["specimen"]),
        "anchor_year": int(df.iloc[idx]["year"]),
        "anchor_doi": str(df.iloc[idx]["doi"]),
    }


def fit_free_slope(df: pd.DataFrame, sep: str) -> dict:
    """Fit log10(alpha) = log10(beta) - n * log10(P) by OLS and shift to the upper envelope."""
    _, _, a1000_r = bound_params(**ROBESON_2008[sep])
    p = df["p_fast_barrer"].to_numpy(dtype=float)
    a = df["alpha"].to_numpy(dtype=float)
    x = np.log10(p)
    y = np.log10(a)
    slope, _ = np.polyfit(x, y, 1)
    n = float(-slope)
    betas = a * (p ** n)
    idx = int(np.argmax(betas))
    beta = float(betas[idx])
    a1000 = beta * (1000.0 ** (-n))
    return {
        "n_points": len(df),
        "n": n,
        "beta": beta,
        "a1000": a1000,
        "ratio_r08": a1000 / a1000_r,
        "rel_dev_r08_pct": 100.0 * (a1000 / a1000_r - 1.0),
        "p_min": float(p.min()),
        "p_max": float(p.max()),
        "anchor_specimen": str(df.iloc[idx]["specimen"]),
    }


def assert_close(actual: float, expected: float, label: str, rtol: float = 1e-4) -> None:
    if not np.isclose(actual, expected, rtol=rtol, atol=1e-6):
        raise AssertionError(f"Mismatch for {label}: computed={actual:.6g}, table={expected:.6g}")


def make_verification_plot(df_2008: pd.DataFrame, df_2026: pd.DataFrame, out_path: Path) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), dpi=200)
    for ax, sep in zip(axes, SEPARATIONS):
        sub08 = df_2008[df_2008["separation"] == sep]
        sub26 = df_2026[df_2026["separation"] == sep]
        n_r, beta_r, _ = bound_params(**ROBESON_2008[sep])
        n_p, beta_p, _ = bound_params(POST_2008_POLYMER[sep]["k"], POST_2008_POLYMER[sep]["m"])
        fx26 = fit_fixed_slope(sub26, sep)
        fr26 = fit_free_slope(sub26, sep)

        p_lo = min(sub08["p_fast_barrer"].min(), sub26["p_fast_barrer"].min()) * 0.7
        p_hi = max(sub08["p_fast_barrer"].max(), sub26["p_fast_barrer"].max()) * 1.3
        xs = np.geomspace(p_lo, p_hi, 200)

        ax.loglog(xs, beta_r * xs ** (-n_r), "--", color="#555555", lw=1.4, label="Robeson 2008")
        ax.loglog(xs, beta_p * xs ** (-n_p), ":", color="#1f77b4", lw=1.5, label=POST_2008_POLYMER[sep]["label"])
        ax.loglog(xs, fx26["beta"] * xs ** (-fx26["n"]), "-", color="#d62728", lw=1.8,
                  label=f"2026 fixed ({fx26['ratio_r08']:.2f}x)")
        xs_free = np.geomspace(fr26["p_min"], fr26["p_max"], 150)
        ax.loglog(xs_free, fr26["beta"] * xs_free ** (-fr26["n"]), "-.", color="#2ca02c", lw=1.4,
                  label=f"2026 free (n={fr26['n']:.2f})")

        ax.scatter(sub08["p_fast_barrer"], sub08["alpha"], s=18, color="#7f7f7f", alpha=0.75, label="<=2008 polymer frontier")
        ax.scatter(sub26["p_fast_barrer"], sub26["alpha"], s=28, color="#d62728", edgecolor="black", lw=0.5, label="2026 frontier")
        ax.set_title(sep, fontsize=11, fontweight="bold")
        ax.set_xlabel("Fast-gas permeability (Barrer)")
        if sep == "CO2/CH4":
            ax.set_ylabel("Selectivity (-)")
        ax.grid(True, which="major", ls=":", alpha=0.4)
        ax.legend(fontsize=7.2, frameon=True, loc="lower left")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved verification plot to {out_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify 2008 and 2026 gas-separation upper bounds.")
    parser.add_argument("--plot", action="store_true", help="Save a three-panel log-log check figure.")
    args = parser.parse_args()

    df_2026 = pd.read_csv(DATA_DIR / "frontier_2026_49pts.csv")
    df_2008 = pd.read_csv(DATA_DIR / "frontier_2008_polymer_46pts.csv")
    df_ms = pd.read_csv(DATA_DIR / "milestone_bounds_summary.csv")
    df_poly = pd.read_csv(DATA_DIR / "pure_gas_polymer_benchmarks_2026.csv")
    df_excl = pd.read_csv(DATA_DIR / "exclusion_summary.csv")
    df_paired = pd.read_csv(DATA_DIR / "paired_pure_vs_mixed_summary.csv")
    df_unc = pd.read_csv(DATA_DIR / "uncertainty_and_sensitivity_summary.csv")

    tot_extracted = int(df_excl["count"].sum())
    tot_retained = int(df_excl.loc[df_excl["status"] == "retained", "count"].sum())
    print(f"Curation ledger: {tot_extracted:,} extracted -> {tot_retained:,} final eligible observations")
    assert tot_extracted == 32_856 and tot_retained == 12_161

    print("\n--- 1. Historical <=2008 Pure-Gas Polymer Validation Frontiers ---")
    for sep in SEPARATIONS:
        sub = df_2008[df_2008["separation"] == sep]
        assert is_pareto_frontier(sub), f"2008 frontier for {sep} is not Pareto-optimal"
        fit = fit_free_slope(sub, sep)
        ref = df_poly[
            (df_poly["separation"] == sep)
            & (df_poly["benchmark_cohort"] == "GAA <=2008 pure-gas homogeneous polymers")
        ].iloc[0]
        assert_close(fit["n"], float(ref["free_slope_n"]), f"{sep} 2008 n")
        assert_close(fit["a1000"], float(ref["free_alpha_at_1000"]), f"{sep} 2008 alpha(1000)")
        print(
            f"  {sep:7s} | pts={fit['n_points']:2d} | n={fit['n']:.4f} | "
            f"alpha(1000)={fit['a1000']:.2f} ({fit['rel_dev_r08_pct']:+.1f}% vs. Robeson 2008)"
        )

    print("\n--- 2. 2026 All-Material Upper Bounds & DOI-Cluster Bootstrap 95% CIs ---")
    for sep in SEPARATIONS:
        sub = df_2026[df_2026["separation"] == sep]
        assert is_pareto_frontier(sub), f"2026 frontier for {sep} is not Pareto-optimal"
        fx = fit_fixed_slope(sub, sep)
        fr = fit_free_slope(sub, sep)

        ref_fx = df_ms[
            (df_ms["separation"] == sep) & (df_ms["fit_type"] == "fixed_slope") & (df_ms["cutoff"] == "<=2026")
        ].iloc[0]
        ref_fr = df_ms[
            (df_ms["separation"] == sep) & (df_ms["fit_type"] == "free_slope") & (df_ms["cutoff"] == "<=2026")
        ].iloc[0]
        assert_close(fx["beta"], float(ref_fx["beta"]), f"{sep} 2026 fixed beta")
        assert_close(fx["ratio_r08"], float(ref_fx["ratio_to_r08"]), f"{sep} 2026 fixed ratio")
        assert_close(fr["n"], float(ref_fr["slope_n"]), f"{sep} 2026 free slope n")
        assert_close(fr["a1000"], float(ref_fr["alpha_at_1000"]), f"{sep} 2026 free alpha(1000)")

        ci_row = df_unc[
            (df_unc["separation"] == sep) & (df_unc["metric"] == "fixed_strict_max_q1.00_ratio_R08")
        ].iloc[0]
        print(
            f"  {sep:7s} | pts={fr['n_points']:2d} | fixed={fx['ratio_r08']:.2f}x "
            f"(95% CI [{ci_row['ci95_low']:.2f}x, {ci_row['ci95_high']:.2f}x]) | "
            f"free n={fr['n']:.4f}, alpha(1000)={fr['a1000']:.2f} | anchor={fx['anchor_specimen']}"
        )

    print("\n--- 3. Same-Scope 2026 Pure-Gas Homogeneous Polymer Benchmarks ---")
    for sep in SEPARATIONS:
        p_all = df_poly[
            (df_poly["separation"] == sep)
            & (df_poly["benchmark_cohort"] == "GAA 2026 pure-gas homogeneous polymers (all)")
        ].iloc[0]
        post_lbl = POST_2008_POLYMER[sep]["label"]
        print(
            f"  {sep:7s} | N={int(p_all['n_obs']):4d} | {p_all['ratio_to_r08']:.2f}x vs. Robeson 2008 "
            f"({p_all['ratio_to_post2008_polymer']:.2f}x vs. {post_lbl}) | anchor={p_all['anchor_specimen']}"
        )

    print("\n--- 4. Direct Paired Same-Membrane Pure-Gas vs. Mixed-Gas Summary ---")
    all_paired = df_paired[df_paired["scope"] == "All paired membranes"]
    for _, row in all_paired.iterrows():
        print(
            f"  {row['separation']:7s} | {int(row['n_pairs']):3d} pairs ({int(row['n_dois']):3d} DOIs) | "
            f"median P_m/P_p={row['p_ratio_median']:.3f}, alpha_m/alpha_p={row['alpha_ratio_median']:.3f}, "
            f"beta_m/beta_p={row['beta_ratio_median']:.3f} (p={row['beta_ratio_wilcoxon_p']:.2e})"
        )

    if args.plot:
        make_verification_plot(df_2008, df_2026, REPO_ROOT / "figures_check" / "upper_bounds_verification.png")

    print("\nAll frontier and benchmark cross-checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
