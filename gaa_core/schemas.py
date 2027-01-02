"""Canonical 12-field membrane record schema, enums, and provenance keys."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Optional, Tuple


class MaterialClass(str, Enum):
    """Eleven standardized membrane material families (Section 2.7)."""

    POLYIMIDE = "Polyimide"
    OTHER_GLASSY = "Other glassy polymer"
    SUBSTITUTED_POLYACETYLENE = "Substituted polyacetylene"
    PERFLUOROPOLYMER = "Perfluoropolymer"
    RUBBERY_PEO = "Rubbery/PEO-based"
    PIM = "PIM"
    TR_POLYMER = "Thermally rearranged polymer"
    CMS = "Carbon molecular sieve"
    MOF_ZEOLITE = "MOF/zeolite"
    MMM = "Mixed-matrix"
    OTHER = "Other"


class MembraneForm(str, Enum):
    """Membrane morphology / thickness-basis classes used in Section 2.3 screening."""

    DENSE_FILM = "dense_film"
    THIN_FILM_COMPOSITE = "thin_film_composite"
    COMPOSITE = "composite"
    HOLLOW_FIBER = "hollow_fiber"
    ASYMMETRIC = "asymmetric"
    POROUS = "porous"
    OTHER = "other"


class GasTestType(str, Enum):
    """Feed gas measurement protocol."""

    PURE_GAS = "pure gas"
    MIXED_GAS = "mixed gas"
    UNKNOWN = "unknown"


class SelectivityType(str, Enum):
    """Definition of reported selectivity."""

    IDEAL = "ideal selectivity"
    MIXED_GAS = "mixed-gas separation factor"
    UNKNOWN = "unknown"


CANONICAL_FIELDS: Tuple[str, ...] = (
    "sample_name",
    "material_class",
    "membrane_form",
    "preparation_method",
    "selective_layer_thickness_um",
    "gas_test_type",
    "selectivity_type",
    "temperature_c",
    "pressure_bar",
    "p_fast_barrer",
    "p_slow_barrer",
    "alpha",
)

PROVENANCE_KEYS: Tuple[str, ...] = (
    "doi",
    "source_location",
    "extraction_route",
    "original_value",
    "original_unit",
    "derivation_inputs",
)


@dataclass
class ProvenanceEntry:
    """Source evidence attached to an extracted or derived numeric field."""

    extraction_route: str  # "table", "text", "derived", "figure"
    source_location: str = ""
    original_value: Optional[str] = None
    original_unit: Optional[str] = None
    derivation_inputs: Optional[Dict[str, float]] = None


@dataclass
class MembraneRecord:
    """Canonical 12-field membrane transport record with bibliographic and eligibility metadata."""

    # 12 canonical extracted fields
    sample_name: str
    material_class: MaterialClass = MaterialClass.OTHER
    membrane_form: MembraneForm = MembraneForm.DENSE_FILM
    preparation_method: str = ""
    selective_layer_thickness_um: Optional[float] = None
    gas_test_type: GasTestType = GasTestType.PURE_GAS
    selectivity_type: SelectivityType = SelectivityType.IDEAL
    temperature_c: Optional[float] = None
    pressure_bar: Optional[float] = None
    p_fast_barrer: Optional[float] = None
    p_slow_barrer: Optional[float] = None
    alpha: Optional[float] = None

    # Task / bibliographic / screening metadata
    gas_pair: str = "CO2/CH4"
    year: Optional[int] = None
    doi: Optional[str] = None
    fast_gas_mole_fraction: Optional[float] = None
    fast_gas_partial_pressure_bar: Optional[float] = None
    converted_from_permeance: bool = False
    thickness_is_apparent_or_support: bool = False
    p_slow_is_back_derived: bool = False
    is_primary_experimental: bool = True
    is_facilitated_or_liquid: bool = False
    provenance: Dict[str, ProvenanceEntry] = field(default_factory=dict)

    def to_field_dict(self) -> Dict[str, object]:
        """Return a flat mapping of the 12 canonical fields."""
        return {
            "sample_name": self.sample_name,
            "material_class": self.material_class.value,
            "membrane_form": self.membrane_form.value,
            "preparation_method": self.preparation_method,
            "selective_layer_thickness_um": self.selective_layer_thickness_um,
            "gas_test_type": self.gas_test_type.value,
            "selectivity_type": self.selectivity_type.value,
            "temperature_c": self.temperature_c,
            "pressure_bar": self.pressure_bar,
            "p_fast_barrer": self.p_fast_barrer,
            "p_slow_barrer": self.p_slow_barrer,
            "alpha": self.alpha,
        }
