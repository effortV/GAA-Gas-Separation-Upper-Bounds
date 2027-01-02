"""Deterministic eligibility screening rules matching Section 2.3 and Section S3."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Set

from .schemas import GasTestType, MembraneForm, MembraneRecord

TARGET_GAS_PAIRS: Set[str] = {"CO2/CH4", "CO2/N2", "O2/N2"}

# Forms that strictly require a verifiable numeric selective-layer thickness (Section 2.3)
FORMS_REQUIRING_THICKNESS: Set[MembraneForm] = {
    MembraneForm.THIN_FILM_COMPOSITE,
    MembraneForm.COMPOSITE,
    MembraneForm.HOLLOW_FIBER,
    MembraneForm.ASYMMETRIC,
    MembraneForm.POROUS,
}

# Uniform measurable-flux regime limits (Section 2.3 and Table S5)
MAX_ALPHA_PRIMARY = 500.0
UNIFORM_CAPS_BARRER: Dict[str, Dict[str, float]] = {
    "CO2/CH4": {"p_fast_max": 100_000.0},
    "CO2/N2": {"p_fast_max": 100_000.0, "p_slow_max": 20_000.0},
    "O2/N2": {"p_fast_max": 50_000.0, "p_slow_max": 20_000.0},
}

MIN_FAST_GAS_PARTIAL_PRESSURE_BAR = 0.1
MAX_STANDARD_CO2_MOLE_FRACTION = 0.50


@dataclass(frozen=True)
class EligibilityResult:
    """Screening decision and list of triggered exclusion flags."""

    eligible: bool
    reasons: List[str]


def check_eligibility(record: MembraneRecord, is_frontier_candidate: bool = False) -> EligibilityResult:
    """Evaluate a MembraneRecord against the six uniform Section 2.3 screening criteria.

    Criteria:
      (i)   Primary experimental research article (no reviews, book chapters, duplicate preprints, simulations).
      (ii)  Positive permeability and selectivity, resolved publication year, target gas pair.
      (iii) Selective-layer thickness basis: verifiable numeric thickness required whenever permeance
            is converted to Barrer and for composite/thin-film/hollow-fiber/asymmetric/porous membranes;
            directly reported intrinsic Barrer values of dense homogeneous films are retained.
      (iv)  Passive solid-membrane transport (no carrier-mediated, facilitated, liquid, or SILM).
      (v)   Mixed-gas records and frontier candidates must have faster-gas partial pressure >= 0.1 bar.
      (vi)  Mixed-gas feeds must be equimolar or CO2-lean (<= 50% CO2); CO2-enriched sweeps (>50% CO2)
            are excluded from primary fitting and analyzed as sensitivity cases.
      Uniform measurable-flux caps: alpha <= 500; P_CO2 <= 100,000; P_O2 <= 50,000;
            directly reported P_N2 <= 20,000 Barrer (back-derived P_fast / alpha values when
            P_slow is unprinted in the primary source do not trigger the slow-gas cap).
    """
    reasons: List[str] = []

    # (i) Primary experimental research article
    if not record.is_primary_experimental:
        reasons.append("non_primary_or_simulation_source")

    # (ii) Positive transport values, resolved year, target pair
    if record.gas_pair not in TARGET_GAS_PAIRS:
        reasons.append("non_target_gas_pair")
    if record.year is None or record.year < 1950 or record.year > 2026:
        reasons.append("missing_or_invalid_year")
    if record.p_fast_barrer is None or record.p_fast_barrer <= 0:
        reasons.append("missing_or_nonpositive_permeability")
    if record.alpha is None or record.alpha <= 0:
        reasons.append("missing_or_nonpositive_selectivity")

    # (iii) Selective-layer thickness verification vs. dense-film direct Barrer retention
    if record.thickness_is_apparent_or_support:
        reasons.append("apparent_or_support_thickness_permeability")
    needs_thickness = record.converted_from_permeance or (record.membrane_form in FORMS_REQUIRING_THICKNESS)
    if needs_thickness and (
        record.selective_layer_thickness_um is None or record.selective_layer_thickness_um <= 0
    ):
        reasons.append("missing_verifiable_selective_layer_thickness")

    # (iv) Passive solid-membrane transport
    if record.is_facilitated_or_liquid:
        reasons.append("facilitated_transport_or_liquid_membrane")

    # (v) Driving-force collapse screening (faster-gas partial pressure >= 0.1 bar)
    p_partial = record.fast_gas_partial_pressure_bar
    if p_partial is None and record.pressure_bar is not None:
        if record.gas_test_type == GasTestType.MIXED_GAS and record.fast_gas_mole_fraction is not None:
            p_partial = record.pressure_bar * record.fast_gas_mole_fraction
        elif record.gas_test_type == GasTestType.PURE_GAS:
            p_partial = record.pressure_bar
    if (record.gas_test_type == GasTestType.MIXED_GAS or is_frontier_candidate) and p_partial is not None:
        if p_partial < MIN_FAST_GAS_PARTIAL_PRESSURE_BAR:
            reasons.append("sub_0.1_bar_fast_gas_partial_pressure")

    # (vi) Standard equimolar or CO2-lean mixed-gas feed composition
    if (
        record.gas_test_type == GasTestType.MIXED_GAS
        and record.gas_pair.startswith("CO2/")
        and record.fast_gas_mole_fraction is not None
        and record.fast_gas_mole_fraction > MAX_STANDARD_CO2_MOLE_FRACTION
    ):
        reasons.append("co2_enriched_mixed_gas_sweep_gt_50pct")

    # Uniform measurable-flux caps
    if record.alpha is not None and record.alpha > MAX_ALPHA_PRIMARY:
        reasons.append("exceeds_alpha_500_cap")
    caps = UNIFORM_CAPS_BARRER.get(record.gas_pair, {})
    if record.p_fast_barrer is not None and "p_fast_max" in caps:
        if record.p_fast_barrer > caps["p_fast_max"]:
            reasons.append("exceeds_p_fast_cap")
    p_slow_prov = record.provenance.get("p_slow_barrer")
    p_slow_is_derived = record.p_slow_is_back_derived or (
        p_slow_prov is not None and p_slow_prov.extraction_route == "derived"
    )
    if record.p_slow_barrer is not None and not p_slow_is_derived and "p_slow_max" in caps:
        if record.p_slow_barrer > caps["p_slow_max"]:
            reasons.append("exceeds_p_slow_cap")

    return EligibilityResult(eligible=(len(reasons) == 0), reasons=reasons)
