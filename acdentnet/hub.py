"""Hugging Face Hub model download helpers."""

from __future__ import annotations

from pathlib import Path

HF_REPO_ID = "sandy4469/acdentnet"
HF_FILENAME = "heatmap_best.pth"

_DEFAULT_CACHE = Path.home() / ".cache" / "acdentnet" / HF_FILENAME


def download_model(cache_dir: Path | None = None) -> Path:
    """Download heatmap_best.pth from Hugging Face Hub and return its local path.

    The file is cached at ``~/.cache/acdentnet/heatmap_best.pth`` on first
    download. Subsequent calls return the cached path without re-downloading.

    Args:
        cache_dir: Override the default cache directory.

    Returns:
        Path to the downloaded weights file.
    """
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise ImportError(
            "huggingface_hub is required to auto-download the model.\n"
            "Install it with: pip install huggingface_hub\n"
            "Or download the weights manually from: "
            f"https://huggingface.co/{HF_REPO_ID}"
        ) from exc

    dest = Path(cache_dir) / HF_FILENAME if cache_dir else _DEFAULT_CACHE
    dest.parent.mkdir(parents=True, exist_ok=True)

    if dest.exists():
        return dest

    print(f"Downloading {HF_FILENAME} from {HF_REPO_ID} ...")
    path = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename=HF_FILENAME,
        local_dir=str(dest.parent),
    )
    return Path(path)


def default_model_path() -> Path:
    """Return the cached model path, downloading if necessary."""
    return download_model()


def ensure_model_cached() -> None:
    """Download the model if not already cached. Called at import time."""
    if _DEFAULT_CACHE.exists():
        return
    try:
        download_model()
    except Exception as e:
        # Don't hard-fail on import if download fails (offline, etc.)
        import warnings
        warnings.warn(
            f"Could not auto-download acdentnet model weights: {e}\n"
            f"Download manually from https://huggingface.co/{HF_REPO_ID} "
            f"and pass the path to DiscrepancyPredictor('path/to/heatmap_best.pth').",
            stacklevel=2,
        )
