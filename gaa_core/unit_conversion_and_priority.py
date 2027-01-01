"""Deterministic unit conversions, three-tier cross-modality priority gate, and pure-gas triad checks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Optional, Tuple

from .schemas import GasTestType, ProvenanceEntry

# Exact SI conversion factor stated in Section 2.2:
# 1 Barrer = 1e-10 cm3(STP) cm cm-2 s-1 cmHg-1 = 3.3464e-16 mol m-1 s-1 Pa-1
BARRER_SI_FACTOR = 3.3464e-16

# 1 GPU = 1e-6 cm3(STP) cm-2 s-1 cmHg-1 = 1 Barrer / um
GPU_TO_BARRER_PER_UM = 1.0

PRESSURE_FACTORS_TO_BAR: Dict[str, float] = {
    "bar": 1.0,
    "bara": 1.0,
    "barg": 1.0,
    "mpa": 10.0,
    "kpa": 0.01,
    "pa": 1.0e-5,
    "atm": 1.01325,
    "psi": 0.0689475729,
    "psia": 0.0689475729,
    "psig": 0.0689475729,
    "torr": 1.01325 / 760.0,
    "mmhg": 1.01325 / 760.0,
    "cmhg": 1.01325 / 76.0,
    "kg/cm2": 0.980665,
}

# Three-tier cross-modality priority order (Section 2.2):
# Tier 1: exact numeric quote in table (rank 0) or running text (rank 1)
# Tier 2: deterministic two-of-three physical derivation (rank 2)
# Tier 3: digitized figure fallback (rank 3)
MODALITY_RANK: Dict[str, int] = {
    "table": 0,
    "text": 1,
    "derived": 2,
    "figure": 3,
}


@dataclass(frozen=True)
class FieldCandidate:
    """Candidate numeric value from a single extraction modality."""

    value: float
    route: str  # "table", "text", "derived", "figure"
    source_location: str = ""
    original_value: Optional[str] = None
    original_unit: Optional[str] = None


def permeance_gpu_to_barrer(permeance_gpu: float, selective_thickness_um: Optional[float]) -> Optional[float]:
    """Convert permeance (GPU) to intrinsic permeability (Barrer) using selective-layer thickness (um).

    Returns None when selective-layer thickness is missing or non-positive, enforcing the
    missing-thickness guard (Fig. 1b and Section 2.3).
    """
    if selective_thickness_um is None or selective_thickness_um <= 0 or permeance_gpu <= 0:
        return None
    return float(permeance_gpu) * float(selective_thickness_um) * GPU_TO_BARRER_PER_UM


def permeability_to_barrer(value: float, unit: str) -> float:
    """Convert a permeability value in Barrer or SI mol m-1 s-1 Pa-1 to Barrer."""
    u = unit.strip().lower().replace(" ", "")
    if u in ("barrer", "barrers"):
        return float(value)
    if u in (
        "molm-1s-1pa-1",
        "mol/(m*s*pa)",
        "mol/(m·s·pa)",
        "molm^-1s^-1pa^-1",
        "mol·m-1·s-1·pa-1",
        "si",
    ):
        return float(value) / BARRER_SI_FACTOR
    if u in ("cm3(stp)cm/(cm2spa)", "cm3cm/(cm2scmhg)"):
        return float(value) * 1.0e10
    raise ValueError(f"Unsupported permeability unit: {unit!r}")


def pressure_to_bar(value: float, unit: str) -> float:
    """Convert pressure from MPa, kPa, Pa, atm, psi/psia, Torr/mmHg/cmHg, or kg/cm2 to bar."""
    u = unit.strip().lower().replace(" ", "")
    if u not in PRESSURE_FACTORS_TO_BAR:
        raise ValueError(f"Unsupported pressure unit: {unit!r}")
    return float(value) * PRESSURE_FACTORS_TO_BAR[u]


def temperature_to_celsius(value: float, unit: str) -> float:
    """Convert temperature from C, K, or F to degrees Celsius."""
    u = unit.strip().lower().replace("°", "")
    if u in ("c", "celsius"):
        return float(value)
    if u in ("k", "kelvin"):
        return float(value) - 273.15
    if u in ("f", "fahrenheit"):
        return (float(value) - 32.0) * 5.0 / 9.0
    raise ValueError(f"Unsupported temperature unit: {unit!r}")


def resolve_three_tier_priority(candidates: Iterable[FieldCandidate]) -> Optional[FieldCandidate]:
    """Select the highest-priority candidate under the Section 2.2 priority gate.

    Order: table (Tier 1) > text (Tier 1) > deterministic derivation (Tier 2) > figure (Tier 3).
    """
    valid = [c for c in candidates if c.route in MODALITY_RANK and c.value is not None]
    if not valid:
        return None
    return min(valid, key=lambda c: MODALITY_RANK[c.route])


def complete_pure_gas_triad(
    p_fast: Optional[FieldCandidate],
    p_slow: Optional[FieldCandidate],
    alpha: Optional[FieldCandidate],
    gas_test_type: GasTestType = GasTestType.PURE_GAS,
    figure_fallbacks: Optional[Dict[str, FieldCandidate]] = None,
) -> Tuple[Optional[float], Optional[float], Optional[float], Dict[str, ProvenanceEntry]]:
    """Apply the Section 2.2 three-tier priority gate to (P_fast, P_slow, alpha).

    1. Lock exact table/text candidates first (Tier 1).
    2. For pure-gas records only, complete any missing single member of the triad via
       alpha = P_fast / P_slow (Tier 2). Mixed-gas separation factors are never derived
       from permeability ratios.
    3. Invoke digitized figure fallbacks only for fields still missing (Tier 3).
    """
    fallbacks = figure_fallbacks or {}
    locked: Dict[str, Optional[FieldCandidate]] = {
        "p_fast": p_fast if (p_fast and p_fast.route in ("table", "text")) else None,
        "p_slow": p_slow if (p_slow and p_slow.route in ("table", "text")) else None,
        "alpha": alpha if (alpha and alpha.route in ("table", "text")) else None,
    }
    prov: Dict[str, ProvenanceEntry] = {}
    for k, cand in locked.items():
        if cand is not None:
            prov[k] = ProvenanceEntry(
                extraction_route=cand.route,
                source_location=cand.source_location,
                original_value=cand.original_value,
                original_unit=cand.original_unit,
            )

    vals: Dict[str, Optional[float]] = {k: (c.value if c is not None else None) for k, c in locked.items()}

    # Tier 2: deterministic pure-gas two-of-three derivation before touching figures
    if gas_test_type == GasTestType.PURE_GAS:
        if vals["alpha"] is None and vals["p_fast"] and vals["p_slow"] and vals["p_slow"] > 0:
            vals["alpha"] = vals["p_fast"] / vals["p_slow"]
            prov["alpha"] = ProvenanceEntry(
                extraction_route="derived",
                derivation_inputs={"p_fast": vals["p_fast"], "p_slow": vals["p_slow"]},
            )
        elif vals["p_slow"] is None and vals["p_fast"] and vals["alpha"] and vals["alpha"] > 0:
            vals["p_slow"] = vals["p_fast"] / vals["alpha"]
            prov["p_slow"] = ProvenanceEntry(
                extraction_route="derived",
                derivation_inputs={"p_fast": vals["p_fast"], "alpha": vals["alpha"]},
            )
        elif vals["p_fast"] is None and vals["p_slow"] and vals["alpha"] and vals["alpha"] > 0:
            vals["p_fast"] = vals["p_slow"] * vals["alpha"]
            prov["p_fast"] = ProvenanceEntry(
                extraction_route="derived",
                derivation_inputs={"p_slow": vals["p_slow"], "alpha": vals["alpha"]},
            )

    # Tier 3: figure fallback only for fields still absent
    raw_inputs = {"p_fast": p_fast, "p_slow": p_slow, "alpha": alpha}
    for k in ("p_fast", "p_slow", "alpha"):
        if vals[k] is None:
            fb = fallbacks.get(k) or (raw_inputs[k] if raw_inputs[k] and raw_inputs[k].route == "figure" else None)
            if fb is not None:
                vals[k] = fb.value
                prov[k] = ProvenanceEntry(
                    extraction_route="figure",
                    source_location=fb.source_location,
                    original_value=fb.original_value,
                    original_unit=fb.original_unit,
                )

    return vals["p_fast"], vals["p_slow"], vals["alpha"], prov


def check_pure_gas_triad(
    p_fast: float, p_slow: float, alpha_reported: float, rel_tol: float = 0.05
) -> Tuple[bool, float]:
    """Check whether independently reported pure-gas (P_fast, P_slow, alpha) agree within rel_tol.

    Returns (passes, signed_relative_error) where signed_relative_error = (alpha_calc - alpha_rep) / alpha_rep.
    """
    if p_fast <= 0 or p_slow <= 0 or alpha_reported <= 0:
        raise ValueError("All pure-gas triad entries must be strictly positive.")
    alpha_calc = p_fast / p_slow
    signed_rel = (alpha_calc - alpha_reported) / alpha_reported
    return abs(signed_rel) <= rel_tol, signed_rel
