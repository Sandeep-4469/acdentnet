from __future__ import annotations

from typing import List

import cv2
import numpy as np
from PIL import Image

# Colors per line index (BGR)
_LINE_COLORS = [
    (0, 255, 255),   # scale      — yellow
    (0, 255, 0),     # incisor_1 / left_arc   — green
    (255, 200, 0),   # incisor_2 / right_arc  — cyan-blue
    (0, 0, 255),     # incisor_3  — red
    (255, 0, 255),   # incisor_4  — magenta
    (255, 128, 0),   # left_arc   — orange
    (128, 0, 255),   # right_arc  — purple
]


def draw_lines(
    img_rgb: np.ndarray,
    lines: List[dict],
    show_labels: bool = True,
) -> np.ndarray:
    """Draw predicted measurement lines and keypoints on a copy of img_rgb.

    Args:
        img_rgb: (H, W, 3) uint8 RGB array.
        lines:   Output of ``build_lines()`` — list of line dicts.
        show_labels: Whether to draw name + mm value next to each line.

    Returns:
        Annotated RGB numpy array.
    """
    canvas = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

    for idx, line in enumerate(lines):
        color = _LINE_COLORS[idx % len(_LINE_COLORS)]
        p1 = (int(line["x1"]), int(line["y1"]))
        p2 = (int(line["x2"]), int(line["y2"]))

        cv2.line(canvas, p1, p2, color, 2, cv2.LINE_AA)
        cv2.circle(canvas, p1, 4, (0, 0, 255), -1)
        cv2.circle(canvas, p2, 4, (0, 0, 255), -1)

        if show_labels:
            mx = int((p1[0] + p2[0]) / 2)
            my = int((p1[1] + p2[1]) / 2)
            mm = line.get("length_mm")
            label = f"{line['name']}: {mm:.1f}mm" if mm is not None else line["name"]
            cv2.putText(
                canvas, label,
                (mx + 4, my - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1, cv2.LINE_AA,
            )

    return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)


def to_pil(img_rgb: np.ndarray) -> Image.Image:
    return Image.fromarray(img_rgb)
