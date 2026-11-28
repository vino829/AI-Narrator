"""VoxCPM2 model loading and RNG seeding (the only module that imports voxcpm/torch)."""

import logging
import random
import time
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)


def load_model(model_path: str, load_denoiser: bool = False):
    """Load the VoxCPM2 model (requires the `tts` extra)."""
    if not (Path(model_path) / "config.json").is_file():
        # VoxCPM would treat a missing folder as a Hugging Face repo id and fail cryptically
        raise FileNotFoundError(
            f"VoxCPM2 weights not found at {model_path}. Run scripts/setup.ps1 (or scripts/setup.sh), "
            "or download openbmb/VoxCPM2 there, or set model.path in config.yaml."
        )
    try:
        from voxcpm import VoxCPM  # pyright: ignore[reportMissingImports]
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise RuntimeError("voxcpm is not installed. Install the TTS stack with: uv sync --extra tts") from e

    log.info("Loading model from %s ...", model_path)
    t0 = time.time()
    model = VoxCPM.from_pretrained(model_path, load_denoiser=load_denoiser)
    log.info("Model loaded in %.1fs", time.time() - t0)
    return model


def model_sample_rate(model, configured: int) -> int:
    """Return the model's real output sample rate, falling back to `configured`.

    Warns when the configured rate disagrees, because writing audio with the
    wrong rate silently changes pitch and speed.
    """
    actual = getattr(getattr(model, "tts_model", None), "sample_rate", None)
    if isinstance(actual, int) and actual > 0:
        if actual != configured:
            log.warning(
                "config output.sample_rate=%d but model outputs %d Hz; using %d",
                configured,
                actual,
                actual,
            )
        return actual
    log.warning("Could not read model sample rate; using config value %d", configured)
    return configured


def set_seed(seed: int) -> None:
    """Seed every RNG the model may draw from.

    VoxCPM.generate() has no seed argument (checked 2026-11-15, voxcpm 2.0.3);
    its sampling noise comes from torch.randn, so the global torch RNG is
    seeded here. This fixes the noise draw; bit-exact output on GPU is still
    not guaranteed (cuDNN / torch.compile kernels may be nondeterministic).
    """
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch  # pyright: ignore[reportMissingImports]
    except ImportError:
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
