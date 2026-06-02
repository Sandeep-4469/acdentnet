"""acdentnet — tooth discrepancy analysis from maxilla/mandible dental images."""

from .discrepancy import DiscrepancyResult, FormulaResult, compute_discrepancy
from .hub import download_model, ensure_model_cached
from .keypoints import build_lines, decode_heatmap, detect_arch
from .predictor import DiscrepancyPredictor
from .utils import load_image, to_pil, to_tensor
from .visualization import draw_lines

# Download model weights on first import if not already cached
ensure_model_cached()

__version__ = "0.1.0"
__all__ = [
    "DiscrepancyPredictor",
    "DiscrepancyResult",
    "FormulaResult",
    "compute_discrepancy",
    "download_model",
    "build_lines",
    "decode_heatmap",
    "detect_arch",
    "load_image",
    "to_pil",
    "to_tensor",
    "draw_lines",
]
