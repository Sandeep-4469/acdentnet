from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

# Moyers lookup table: key = round(10.5 + sum/2, 1) → predicted space per side (mm)
_MOYERS_TABLE: Dict[str, Dict[float, float]] = {
    "male": {
        19.5: 20.44, 20.0: 20.77, 20.5: 21.11, 21.0: 21.44, 21.5: 21.78,
        22.0: 22.11, 22.5: 22.44, 23.0: 22.78, 23.5: 23.11, 24.0: 23.45,
        24.5: 23.78, 25.0: 24.12, 25.5: 24.45,
    },
    "female": {
        19.5: 20.39, 20.0: 20.72, 20.5: 21.05, 21.0: 21.37, 21.5: 21.70,
        22.0: 22.02, 22.5: 22.35, 23.0: 22.68, 23.5: 23.00, 24.0: 23.33,
        24.5: 23.65, 25.0: 23.98, 25.5: 24.31,
    },
}


@dataclass
class FormulaResult:
    """Discrepancy values for one formula (Tanaka-Johnston or Moyers)."""

    formula: str
    predicted_per_side_mm: float
    left_discrepancy_mm: float
    right_discrepancy_mm: float
    mean_discrepancy_mm: float

    def interpretation(self) -> str:
        m = self.mean_discrepancy_mm
        if m > 0:
            return f"spacing ({m:+.2f} mm)"
        elif m < 0:
            return f"crowding ({m:+.2f} mm)"
        return "ideal"

    def to_dict(self) -> dict:
        return {
            "formula": self.formula,
            "predicted_per_side_mm": round(self.predicted_per_side_mm, 3),
            "left_discrepancy_mm": round(self.left_discrepancy_mm, 3),
            "right_discrepancy_mm": round(self.right_discrepancy_mm, 3),
            "mean_discrepancy_mm": round(self.mean_discrepancy_mm, 3),
            "interpretation": self.interpretation(),
        }


@dataclass
class DiscrepancyResult:
    """Full discrepancy analysis for one arch."""

    arch: str
    gender: str
    has_scale: bool
    lines: List[dict]
    # mm fields — None when has_scale=False
    lower_incisor_sum_mm: Optional[float] = None
    left_available_mm: Optional[float] = None
    right_available_mm: Optional[float] = None
    tanaka: Optional[FormulaResult] = None
    moyers: Optional[FormulaResult] = None
    # px fields — always present
    lower_incisor_sum_px: Optional[float] = None
    left_available_px: Optional[float] = None
    right_available_px: Optional[float] = None

    def to_dict(self) -> dict:
        d: dict = {
            "arch": self.arch,
            "gender": self.gender,
            "has_scale": self.has_scale,
        }
        if self.has_scale:
            d["lower_incisor_sum_mm"] = round(self.lower_incisor_sum_mm, 3)
            d["left_available_mm"] = round(self.left_available_mm, 3)
            d["right_available_mm"] = round(self.right_available_mm, 3)
            d["tanaka_johnston"] = self.tanaka.to_dict()
            d["moyers"] = self.moyers.to_dict()
        else:
            d["note"] = "No scale reference — measurements in pixels only"
            d["lower_incisor_sum_px"] = round(self.lower_incisor_sum_px, 2)
            d["left_available_px"] = round(self.left_available_px, 2)
            d["right_available_px"] = round(self.right_available_px, 2)
            d["tanaka_johnston"] = None
            d["moyers"] = None
        d["lines"] = self.lines
        return d


def _tanaka_per_side(incisor_sum_mm: float, arch: str) -> float:
    if arch == "maxilla":
        return (incisor_sum_mm / 2.0) + 11.0
    return (incisor_sum_mm / 2.0) + 10.5


def _moyers_per_side(incisor_sum_mm: float, gender: str) -> float:
    table = _MOYERS_TABLE.get(gender.lower(), _MOYERS_TABLE["male"])
    lookup_key = round(10.5 + incisor_sum_mm / 2.0, 1)
    closest = min(table.keys(), key=lambda k: abs(lookup_key - k))
    return float(table[closest])


def compute_discrepancy(
    lines: List[dict],
    arch: str,
    gender: str,
    has_scale: bool = True,
    lower_incisor_sum_mm: Optional[float] = None,
) -> DiscrepancyResult:
    """Compute tooth discrepancy from predicted measurement lines.

    Args:
        lines: Output of ``build_lines()`` — list of line dicts.
        arch: ``"maxilla"`` or ``"mandible"``.
        gender: ``"male"`` or ``"female"``.
        has_scale: Whether a 5mm physical scale reference was present in the image.
            If False, measurements are returned in pixels only and Tanaka/Moyers
            formulas are skipped.
        lower_incisor_sum_mm: Required for maxilla when has_scale=True.

    Returns:
        :class:`DiscrepancyResult`.
    """
    # --- pixel-only path ---
    if not has_scale:
        incisor_lines = [ln for ln in lines if ln["name"].startswith("incisor_")]
        incisor_sum_px = sum(ln["length_px"] for ln in incisor_lines)
        left_px = next(ln["length_px"] for ln in lines if ln["name"] == "left_arc")
        right_px = next(ln["length_px"] for ln in lines if ln["name"] == "right_arc")
        return DiscrepancyResult(
            arch=arch,
            gender=gender,
            has_scale=False,
            lines=lines,
            lower_incisor_sum_px=incisor_sum_px,
            left_available_px=left_px,
            right_available_px=right_px,
        )

    # --- mm path (scale present) ---
    if arch == "mandible":
        incisor_lines = [ln for ln in lines if ln["name"].startswith("incisor_")]
        if len(incisor_lines) != 4:
            raise ValueError("Mandible inference must produce 4 incisor lines.")
        incisor_sum = sum(ln["length_mm"] for ln in incisor_lines)
        left_arc = next(ln["length_mm"] for ln in lines if ln["name"] == "left_arc")
        right_arc = next(ln["length_mm"] for ln in lines if ln["name"] == "right_arc")
    else:
        if lower_incisor_sum_mm is None:
            raise ValueError(
                "lower_incisor_sum_mm must be provided for maxilla discrepancy. "
                "Run mandible inference first and pass the incisor sum."
            )
        incisor_sum = lower_incisor_sum_mm
        left_arc = next(ln["length_mm"] for ln in lines if ln["name"] == "left_arc")
        right_arc = next(ln["length_mm"] for ln in lines if ln["name"] == "right_arc")

    tanaka_pred = _tanaka_per_side(incisor_sum, arch)
    moyers_pred = _moyers_per_side(incisor_sum, gender)

    tanaka = FormulaResult(
        formula="Tanaka-Johnston",
        predicted_per_side_mm=tanaka_pred,
        left_discrepancy_mm=left_arc - tanaka_pred,
        right_discrepancy_mm=right_arc - tanaka_pred,
        mean_discrepancy_mm=((left_arc - tanaka_pred) + (right_arc - tanaka_pred)) / 2.0,
    )
    moyers = FormulaResult(
        formula="Moyers",
        predicted_per_side_mm=moyers_pred,
        left_discrepancy_mm=left_arc - moyers_pred,
        right_discrepancy_mm=right_arc - moyers_pred,
        mean_discrepancy_mm=((left_arc - moyers_pred) + (right_arc - moyers_pred)) / 2.0,
    )

    return DiscrepancyResult(
        arch=arch,
        gender=gender,
        has_scale=True,
        lines=lines,
        lower_incisor_sum_mm=incisor_sum,
        left_available_mm=left_arc,
        right_available_mm=right_arc,
        tanaka=tanaka,
        moyers=moyers,
    )
