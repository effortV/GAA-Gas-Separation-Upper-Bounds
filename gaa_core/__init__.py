"""Deterministic core rules and scoring modules for the General Autonomous Agent (GAA)."""

from .schemas import (
    CANONICAL_FIELDS,
    GasTestType,
    MaterialClass,
    MembraneForm,
    MembraneRecord,
    ProvenanceEntry,
    SelectivityType,
)
from .unit_conversion_and_priority import (
    BARRER_SI_FACTOR,
    FieldCandidate,
    check_pure_gas_triad,
    complete_pure_gas_triad,
    permeability_to_barrer,
    permeance_gpu_to_barrer,
    pressure_to_bar,
    resolve_three_tier_priority,
    temperature_to_celsius,
)
from .eligibility_filter import (
    EligibilityResult,
    UNIFORM_CAPS_BARRER,
    check_eligibility,
)
from .axis_calibration_reference import (
    AxisCalibration,
    fit_axis_calibration,
    pixels_to_physical,
)
from .evaluation_metrics import (
    AuditSummary,
    check_numeric_tolerance,
    compute_field_metrics,
    compute_pair_metrics,
    compute_signed_error_stats,
    evaluate_blind_test_csv,
)

__all__ = [
    "CANONICAL_FIELDS",
    "GasTestType",
    "MaterialClass",
    "MembraneForm",
    "MembraneRecord",
    "ProvenanceEntry",
    "SelectivityType",
    "BARRER_SI_FACTOR",
    "FieldCandidate",
    "permeance_gpu_to_barrer",
    "permeability_to_barrer",
    "pressure_to_bar",
    "temperature_to_celsius",
    "resolve_three_tier_priority",
    "complete_pure_gas_triad",
    "check_pure_gas_triad",
    "UNIFORM_CAPS_BARRER",
    "EligibilityResult",
    "check_eligibility",
    "AxisCalibration",
    "fit_axis_calibration",
    "pixels_to_physical",
    "AuditSummary",
    "check_numeric_tolerance",
    "compute_field_metrics",
    "compute_pair_metrics",
    "compute_signed_error_stats",
    "evaluate_blind_test_csv",
]
