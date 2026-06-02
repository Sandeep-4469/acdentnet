from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Literal, Optional, Union

import torch
from PIL import Image

from .discrepancy import DiscrepancyResult, compute_discrepancy
from .hub import default_model_path
from .keypoints import build_lines, decode_heatmap, detect_arch
from .model import HeatmapNet
from .utils import ImageInput, load_image, to_tensor
from .visualization import draw_lines
from .visualization import to_pil as _arr_to_pil

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
Arch = Literal["maxilla", "mandible"]
Gender = Literal["male", "female"]


def _load_checkpoint(model: HeatmapNet, path: Path, device: torch.device) -> None:
    raw = torch.load(str(path), map_location=device)

    # Handle various checkpoint formats
    state: Dict = raw
    if isinstance(raw, dict):
        for key in ("state_dict", "model_state_dict", "model", "net"):
            if key in raw and isinstance(raw[key], dict):
                state = raw[key]
                break

    # Strip common prefixes
    for prefix in ("module.", "net.", "model."):
        if any(k.startswith(prefix) for k in state):
            state = {k[len(prefix):] if k.startswith(prefix) else k: v for k, v in state.items()}

    model.load_state_dict(state, strict=True)


class DiscrepancyPredictor:
    """Predict tooth discrepancy from a maxilla or mandible dental image.

    Uses a HeatmapNet (ResNet50) model to localise 14 keypoints that define
    measurement lines, then applies Tanaka-Johnston and Moyers formulas to
    compute the available vs required space discrepancy.

    Args:
        model_path: Path to the ``heatmap_best.pth`` weights file.
        device: PyTorch device string. Auto-selects GPU when available if None.

    Example::

        from acdentnet import DiscrepancyPredictor

        # Auto-downloads model from Hugging Face Hub on first use
        predictor = DiscrepancyPredictor()

        # Or point to a local weights file
        predictor = DiscrepancyPredictor("models/heatmap_best.pth")

        # Mandible
        result = predictor.predict("mandible.jpg", arch="mandible", gender="male")
        print(result.tanaka.mean_discrepancy_mm)
        print(result.moyers.interpretation())

        # Maxilla (needs incisor sum from mandible)
        result_max = predictor.predict(
            "maxilla.jpg",
            arch="maxilla",
            gender="male",
            lower_incisor_sum_mm=result.lower_incisor_sum_mm,
        )

        # Annotated image
        predictor.annotate_and_save("mandible.jpg", "out.jpg", arch="mandible")
    """

    def __init__(
        self,
        model_path: Union[str, Path, None] = None,
        device: Optional[str] = None,
    ) -> None:
        if model_path is None:
            model_path = default_model_path()
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"Model weights not found: {model_path}")

        self._device = torch.device(device) if device else DEVICE
        self._model = HeatmapNet().to(self._device)
        _load_checkpoint(self._model, model_path, self._device)
        self._model.eval()
        self.model_path = model_path

    # ------------------------------------------------------------------
    # Core inference
    # ------------------------------------------------------------------

    def _run_model(self, image: ImageInput):
        img_rgb, _, _ = load_image(image)
        tensor = to_tensor(img_rgb).to(self._device)
        with torch.no_grad():
            hm = self._model(tensor)[0].cpu().numpy()
        return img_rgb, hm

    def predict(
        self,
        image: ImageInput,
        arch: Optional[Arch] = None,
        gender: Gender = "male",
        has_scale: bool = True,
        lower_incisor_sum_mm: Optional[float] = None,
    ) -> DiscrepancyResult:
        """Run inference and return a full discrepancy analysis.

        Args:
            image: File path, PIL Image, or numpy array.
            arch: ``"maxilla"`` or ``"mandible"``. Auto-detected if None.
            gender: Used for the Moyers lookup table.
            has_scale: Set to False if the image has no 5mm scale reference.
                Measurements will be in pixels only and Tanaka/Moyers formulas
                will be skipped.
            lower_incisor_sum_mm: Sum of 4 lower incisor widths in mm, required
                when ``arch="maxilla"`` and ``has_scale=True``.

        Returns:
            :class:`DiscrepancyResult` with Tanaka-Johnston and Moyers results,
            or pixel-only measurements if ``has_scale=False``.
        """
        _, hm = self._run_model(image)
        coords, confs = decode_heatmap(hm)
        resolved_arch: Arch = arch or detect_arch(confs)
        lines = build_lines(coords, resolved_arch, has_scale=has_scale)
        return compute_discrepancy(lines, resolved_arch, gender, has_scale, lower_incisor_sum_mm)

    # ------------------------------------------------------------------
    # Annotation helpers
    # ------------------------------------------------------------------

    def annotate(
        self,
        image: ImageInput,
        arch: Optional[Arch] = None,
        gender: Gender = "male",
        has_scale: bool = True,
        lower_incisor_sum_mm: Optional[float] = None,
        show_labels: bool = True,
    ) -> Image.Image:
        """Run inference and return an annotated PIL Image with measurement lines."""
        img_rgb, hm = self._run_model(image)
        coords, confs = decode_heatmap(hm)
        resolved_arch: Arch = arch or detect_arch(confs)
        lines = build_lines(coords, resolved_arch, has_scale=has_scale)
        annotated = draw_lines(img_rgb, lines, show_labels=show_labels)
        return _arr_to_pil(annotated)

    def annotate_and_save(
        self,
        image: ImageInput,
        output_path: Union[str, Path],
        arch: Optional[Arch] = None,
        gender: Gender = "male",
        has_scale: bool = True,
        lower_incisor_sum_mm: Optional[float] = None,
        show_labels: bool = True,
    ) -> Path:
        """Run inference, annotate, and save to output_path. Returns the path."""
        pil = self.annotate(image, arch=arch, gender=gender, has_scale=has_scale,
                            lower_incisor_sum_mm=lower_incisor_sum_mm,
                            show_labels=show_labels)
        out = Path(output_path)
        pil.save(out)
        return out

    # ------------------------------------------------------------------
    # JSON export
    # ------------------------------------------------------------------

    def predict_to_json(
        self,
        image: ImageInput,
        arch: Optional[Arch] = None,
        gender: Gender = "male",
        has_scale: bool = True,
        lower_incisor_sum_mm: Optional[float] = None,
        indent: int = 2,
    ) -> str:
        result = self.predict(image, arch=arch, gender=gender, has_scale=has_scale,
                              lower_incisor_sum_mm=lower_incisor_sum_mm)
        return json.dumps(result.to_dict(), indent=indent)

    def __repr__(self) -> str:
        return f"DiscrepancyPredictor(model='{self.model_path.name}', device='{self._device}')"
