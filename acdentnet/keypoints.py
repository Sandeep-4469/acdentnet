from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np

IMG_SIZE = 512
HEATMAP_SIZE = 128
NUM_KPS = 14


def decode_heatmap(
    hm: "np.ndarray",
) -> Tuple[List[List[float]], List[float]]:
    """Decode NUM_KPS heatmaps into (x, y) coords and per-keypoint confidence.

    Args:
        hm: numpy array of shape (NUM_KPS, H, W).

    Returns:
        coords: list of [x, y] in 512×512 image space.
        confs:  list of peak confidence values.
    """
    coords, confs = [], []
    for i in range(NUM_KPS):
        peak = float(hm[i].max())
        y, x = np.unravel_index(np.argmax(hm[i]), hm[i].shape)
        coords.append([
            float(x) * IMG_SIZE / HEATMAP_SIZE,
            float(y) * IMG_SIZE / HEATMAP_SIZE,
        ])
        confs.append(peak)
    return coords, confs


def detect_arch(confs: List[float]) -> str:
    """Auto-detect arch from heatmap confidences.

    Maxilla uses KPs 0-5; mandible uses all 14.
    If mean confidence of KPs 6-13 is very low relative to 0-5 → maxilla.
    """
    high = float(np.mean(confs[:6]))
    low = float(np.mean(confs[6:]))
    return "maxilla" if low < 0.15 * high else "mandible"


def line_length(p1: List[float], p2: List[float]) -> float:
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def build_lines(
    coords: List[List[float]],
    arch: str,
    has_scale: bool = True,
) -> List[Dict]:
    """Pack flat keypoint list into named line dicts and sort arcs L→R.

    Each line dict has: name, x1, y1, x2, y2, length_px.
    If has_scale is True, also attaches length_mm using the first line as 5mm reference.
    """

    def _line(name: str, i1: int, i2: int) -> Dict:
        p1, p2 = coords[i1], coords[i2]
        return {
            "name": name,
            "x1": float(p1[0]),
            "y1": float(p1[1]),
            "x2": float(p2[0]),
            "y2": float(p2[1]),
            "length_px": line_length(p1, p2),
        }

    if arch == "maxilla":
        scale = _line("scale", 0, 1)
        arc_a = _line("arc_a", 2, 3)
        arc_b = _line("arc_b", 4, 5)
        arcs = sorted([arc_a, arc_b], key=lambda d: 0.5 * (d["x1"] + d["x2"]))
        arcs[0]["name"] = "left_arc"
        arcs[1]["name"] = "right_arc"
        lines = [scale, arcs[0], arcs[1]]
    else:
        scale = _line("scale", 0, 1)
        incisors = [
            _line("incisor_1", 2, 3),
            _line("incisor_2", 4, 5),
            _line("incisor_3", 6, 7),
            _line("incisor_4", 8, 9),
        ]
        arc_a = _line("arc_a", 10, 11)
        arc_b = _line("arc_b", 12, 13)
        arcs = sorted([arc_a, arc_b], key=lambda d: 0.5 * (d["x1"] + d["x2"]))
        arcs[0]["name"] = "left_arc"
        arcs[1]["name"] = "right_arc"
        lines = [scale, *incisors, arcs[0], arcs[1]]

    # Attach mm measurements only when a physical scale reference is present
    if has_scale:
        scale_px = lines[0]["length_px"]
        if scale_px > 1e-6:
            px_to_mm = 5.0 / scale_px
            for line in lines:
                line["length_mm"] = round(line["length_px"] * px_to_mm, 3)

    return lines
