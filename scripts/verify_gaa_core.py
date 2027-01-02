"""Verification runner exercising all deterministic gaa_core modules and the 15-paper blind-test CSV."""

from __future__ import annotations

import math
import sys
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from gaa_core import (
    BARRER_SI_FACTOR,
    CANONICAL_FIELDS,
    FieldCandidate,
    GasTestType,
    MaterialClass,
    MembraneForm,
    MembraneRecord,
    ProvenanceEntry,
    SelectivityType,
    check_eligibility,
    check_numeric_tolerance,
    check_pure_gas_triad,
    complete_pure_gas_triad,
    compute_field_metrics,
    compute_pair_metrics,
    compute_signed_error_stats,
    evaluate_blind_test_csv,
    fit_axis_calibration,
    permeability_to_barrer,
    permeance_gpu_to_barrer,
    pixels_to_physical,
    pressure_to_bar,
    resolve_three_tier_priority,
    temperature_to_celsius,
)


def test_schemas_and_yaml() -> None:
    assert len(CANONICAL_FIELDS) == 12
    rec = MembraneRecord(
        sample_name="PIM-PI-8",
        material_class=MaterialClass.PIM,
        membrane_form=MembraneForm.DENSE_FILM,
        gas_test_type=GasTestType.PURE_GAS,
        selectivity_type=SelectivityType.IDEAL,
        temperature_c=30.0,
        pressure_bar=1.0,
        p_fast_barrer=3700.0,
        p_slow_barrer=260.0,
        alpha=14.23,
        year=2008,
        doi="10.1002/adma.200702400",
    )
    fd = rec.to_field_dict()
    assert set(fd.keys()) == set(CANONICAL_FIELDS)
    yaml_path = REPO_ROOT / "gaa_core" / "task_config_example.yaml"
    yaml_txt = yaml_path.read_text(encoding="utf-8")
    for token in ("performance_rel: 0.05", "temperature_abs_C: 1.0", "CO2/CH4", "3.3464e-16"):
        assert token in yaml_txt, f"Missing expected YAML entry: {token}"


def test_unit_conversions_and_priority() -> None:
    assert math.isclose(permeance_gpu_to_barrer(100.0, 0.5), 50.0, rel_tol=1e-12)
    assert permeance_gpu_to_barrer(100.0, None) is None
    assert math.isclose(permeability_to_barrer(BARRER_SI_FACTOR * 1000.0, "mol m-1 s-1 Pa-1"), 1000.0, rel_tol=1e-12)
    assert math.isclose(pressure_to_bar(0.2, "MPa"), 2.0, rel_tol=1e-12)
    assert math.isclose(pressure_to_bar(100.0, "kPa"), 1.0, rel_tol=1e-12)
    assert math.isclose(pressure_to_bar(1.0, "atm"), 1.01325, rel_tol=1e-12)
    assert math.isclose(pressure_to_bar(100.0, "psia"), 6.89475729, rel_tol=1e-6)
    assert math.isclose(pressure_to_bar(760.0, "Torr"), 1.01325, rel_tol=1e-12)
    assert math.isclose(temperature_to_celsius(298.15, "K"), 25.0, abs_tol=1e-9)
    assert math.isclose(temperature_to_celsius(77.0, "F"), 25.0, abs_tol=1e-9)

    # Three-tier priority gate: table > text > derived > figure
    chosen = resolve_three_tier_priority(
        [
            FieldCandidate(180.0, "figure", "Fig. 4"),
            FieldCandidate(185.2, "text", "p.4"),
            FieldCandidate(185.2, "table", "Table 1"),
        ]
    )
    assert chosen is not None and chosen.route == "table"

    # Pure-gas triad completion locks table/text first and derives alpha before figure fallback
    pf, ps, al, prov = complete_pure_gas_triad(
        p_fast=FieldCandidate(3700.0, "table", "Table 1"),
        p_slow=FieldCandidate(260.0, "table", "Table 1"),
        alpha=None,
        gas_test_type=GasTestType.PURE_GAS,
        figure_fallbacks={"alpha": FieldCandidate(15.0, "figure", "Fig. 2")},
    )
    assert math.isclose(pf, 3700.0) and math.isclose(ps, 260.0)
    assert math.isclose(al, 3700.0 / 260.0, rel_tol=1e-9)
    assert prov["alpha"].extraction_route == "derived"

    # Mixed-gas separation factor is NOT derived from permeability ratio; uses figure fallback instead
    _, _, al_mix, prov_mix = complete_pure_gas_triad(
        p_fast=FieldCandidate(2847.4, "text", "p.6"),
        p_slow=FieldCandidate(15.7, "text", "p.6"),
        alpha=None,
        gas_test_type=GasTestType.MIXED_GAS,
        figure_fallbacks={"alpha": FieldCandidate(185.2, "figure", "Fig. 3")},
    )
    assert math.isclose(al_mix, 185.2) and prov_mix["alpha"].extraction_route == "figure"

    # Pure-gas +/-5% triad consistency check
    ok, rel = check_pure_gas_triad(3700.0, 260.0, 14.23, rel_tol=0.05)
    assert ok and abs(rel) < 0.001
    ok_bad, _ = check_pure_gas_triad(100.0, 10.0, 15.0, rel_tol=0.05)
    assert not ok_bad


def test_eligibility_filter() -> None:
    # 1. Valid dense film without printed thickness -> retained
    dense_ok = MembraneRecord(
        sample_name="Dense-PI",
        membrane_form=MembraneForm.DENSE_FILM,
        selective_layer_thickness_um=None,
        gas_pair="CO2/CH4",
        year=2024,
        p_fast_barrer=500.0,
        alpha=50.0,
    )
    assert check_eligibility(dense_ok).eligible

    # 2. Composite membrane without verifiable thickness -> excluded
    comp_missing = MembraneRecord(
        sample_name="Composite-NoH",
        membrane_form=MembraneForm.COMPOSITE,
        selective_layer_thickness_um=None,
        gas_pair="O2/N2",
        year=2016,
        p_fast_barrer=190.9,
        alpha=25.6,
    )
    res = check_eligibility(comp_missing)
    assert not res.eligible and "missing_verifiable_selective_layer_thickness" in res.reasons

    # 3. Facilitated transport / liquid membrane -> excluded
    fac = MembraneRecord(
        sample_name="Carrier-Mem",
        gas_pair="CO2/N2",
        year=2024,
        p_fast_barrer=1200.0,
        alpha=120.0,
        is_facilitated_or_liquid=True,
    )
    assert "facilitated_transport_or_liquid_membrane" in check_eligibility(fac).reasons

    # 4. Mixed-gas sub-0.1 bar partial pressure & >50% CO2 sweep -> excluded
    low_p = MembraneRecord(
        sample_name="LowP",
        gas_pair="CO2/CH4",
        gas_test_type=GasTestType.MIXED_GAS,
        year=2025,
        pressure_bar=0.5,
        fast_gas_mole_fraction=0.1,  # p_fast = 0.05 bar < 0.1
        p_fast_barrer=100.0,
        alpha=40.0,
    )
    assert "sub_0.1_bar_fast_gas_partial_pressure" in check_eligibility(low_p).reasons

    co2_rich = MembraneRecord(
        sample_name="CAU-10pydc-90pct",
        gas_pair="CO2/CH4",
        gas_test_type=GasTestType.MIXED_GAS,
        year=2026,
        pressure_bar=1.0,
        fast_gas_mole_fraction=0.90,
        p_fast_barrer=2340.0,
        alpha=219.0,
    )
    assert "co2_enriched_mixed_gas_sweep_gt_50pct" in check_eligibility(co2_rich).reasons

    # 5. Uniform caps: alpha > 500, P_CO2 > 100,000, P_O2 > 50,000, directly reported P_N2 > 20,000
    ultra_a = MembraneRecord(sample_name="CMS-Ultra", gas_pair="CO2/CH4", year=2019, p_fast_barrer=22.0, alpha=1732.0)
    assert "exceeds_alpha_500_cap" in check_eligibility(ultra_a).reasons
    hi_o2 = MembraneRecord(sample_name="HiO2", gas_pair="O2/N2", year=2020, p_fast_barrer=60000.0, p_slow_barrer=25000.0, alpha=2.4)
    r_o2 = check_eligibility(hi_o2)
    assert "exceeds_p_fast_cap" in r_o2.reasons and "exceeds_p_slow_cap" in r_o2.reasons

    # 6. Unprinted slow-gas permeability (e.g., PSEPA-Bu: P_O2 = 37,000, alpha = 1.33, P_N2 unprinted;
    #    back-derived P_O2 / alpha = 27,820 Barrer) is NOT excluded by the directly reported P_N2 <= 20,000 cap
    psepa_bu_unprinted = MembraneRecord(
        sample_name="PSEPA-Bu",
        material_class=MaterialClass.SUBSTITUTED_POLYACETYLENE,
        membrane_form=MembraneForm.DENSE_FILM,
        selective_layer_thickness_um=95.0,
        gas_pair="O2/N2",
        year=2024,
        p_fast_barrer=37000.0,
        p_slow_barrer=None,
        alpha=1.33,
    )
    assert check_eligibility(psepa_bu_unprinted).eligible
    psepa_bu_derived = MembraneRecord(
        sample_name="PSEPA-Bu",
        material_class=MaterialClass.SUBSTITUTED_POLYACETYLENE,
        membrane_form=MembraneForm.DENSE_FILM,
        selective_layer_thickness_um=95.0,
        gas_pair="O2/N2",
        year=2024,
        p_fast_barrer=37000.0,
        p_slow_barrer=37000.0 / 1.33,
        alpha=1.33,
        provenance={"p_slow_barrer": ProvenanceEntry(extraction_route="derived", source_location="Table 3 p.10")},
    )
    assert check_eligibility(psepa_bu_derived).eligible


def test_axis_calibration() -> None:
    # Linear axis
    cal_lin = fit_axis_calibration(np.array([100.0, 200.0, 300.0]), np.array([0.0, 50.0, 100.0]), log_scale=False)
    out_lin = pixels_to_physical(np.array([150.0, 250.0]), cal_lin)
    assert np.allclose(out_lin, [25.0, 75.0], rtol=1e-12)
    assert math.isclose(cal_lin.r_squared, 1.0, rel_tol=1e-12)

    # Logarithmic axis
    cal_log = fit_axis_calibration(np.array([100.0, 200.0, 300.0]), np.array([1.0, 10.0, 100.0]), log_scale=True)
    out_log = pixels_to_physical(np.array([150.0, 250.0]), cal_log)
    assert np.allclose(out_log, [10.0**0.5, 10.0**1.5], rtol=1e-12)


def test_evaluation_metrics_and_blind_audit() -> None:
    assert check_numeric_tolerance(104.9, 100.0, rel_tol=0.05) == "C"
    assert check_numeric_tolerance(105.1, 100.0, rel_tol=0.05) == "W"
    assert check_numeric_tolerance(25.9, 25.0, rel_tol=0.0, abs_tol=1.0) == "C"
    assert check_numeric_tolerance(None, 25.0, rel_tol=0.05) == "M"

    fm = compute_field_metrics(1138, 33, 8)
    assert math.isclose(fm["field_accuracy_pct"], 96.522476675, rel_tol=1e-6)
    p, r, f1 = compute_pair_metrics(97, 103, 104)
    assert math.isclose(f1, 93.719806763, rel_tol=1e-6)

    stats = compute_signed_error_stats([-2.0, 0.0, 0.0, 1.5, 6.0])
    assert math.isclose(stats["median_signed_pct"], 0.0)
    assert math.isclose(stats["within_5pct"], 80.0)

    audit_csv = REPO_ROOT / "data" / "blind_test_15papers_item_audit.csv"
    summary = evaluate_blind_test_csv(audit_csv)
    assert summary.n_papers == 15
    assert summary.n_matched_records == 104
    assert summary.n_extracted_pairs == 103
    assert summary.n_eval_fields == 1179
    assert (summary.n_correct, summary.n_wrong, summary.n_missing) == (1138, 33, 8)
    assert math.isclose(summary.field_accuracy_pct, 96.52, abs_tol=0.01)
    assert math.isclose(summary.non_missing_precision_pct, 97.18, abs_tol=0.01)
    assert math.isclose(summary.missingness_pct, 0.68, abs_tol=0.01)
    assert math.isclose(summary.pair_precision_5pct, 94.17, abs_tol=0.01)
    assert math.isclose(summary.pair_recall_5pct, 93.27, abs_tol=0.01)
    assert math.isclose(summary.pair_f1_5pct, 93.72, abs_tol=0.01)
    assert math.isclose(summary.pair_f1_10pct, 94.69, abs_tol=0.01)

    print(
        f"Blind-test audit verified ({summary.n_papers} papers, {summary.n_matched_records} matched records, "
        f"{summary.n_eval_fields} fields): "
        f"acc={summary.field_accuracy_pct:.2f}%, non-miss prec={summary.non_missing_precision_pct:.2f}%, "
        f"miss={summary.missingness_pct:.2f}%, "
        f"pair P/R/F1 (+/-5%)={summary.pair_precision_5pct:.2f}%/{summary.pair_recall_5pct:.2f}%/{summary.pair_f1_5pct:.2f}%, "
        f"F1 (+/-10%)={summary.pair_f1_10pct:.2f}%"
    )


def test_frontier_provenance_completeness() -> None:
    import csv
    fr_csv = REPO_ROOT / "data" / "frontier_2026_48pts.csv"
    with fr_csv.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 48, f"Expected 48 frontier coordinates, found {len(rows)}"
    for r in rows:
        for col in ("extraction_modality", "source_location_p", "source_location_alpha", "doi"):
            val = (r.get(col) or "").strip()
            assert val and val.lower() != "nan", f"Missing/nan provenance in {r['separation']} {r['rank']} {col}: {val!r}"


def main() -> None:
    test_schemas_and_yaml()
    test_unit_conversions_and_priority()
    test_eligibility_filter()
    test_axis_calibration()
    test_evaluation_metrics_and_blind_audit()
    test_frontier_provenance_completeness()
    print("ALL gaa_core VERIFICATION CHECKS PASSED.")


if __name__ == "__main__":
    main()
