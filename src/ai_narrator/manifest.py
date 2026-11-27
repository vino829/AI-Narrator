"""
Segment cache keys and per-chapter manifest.

A segment's audio can be reused only if everything that influences the model
output is unchanged. The cache key is a SHA-256 over:
  - the exact generate() kwargs (final prompt text incl. style prefix, cfg,
    timesteps, prompt_text), with audio file paths replaced by the SHA-256 of
    the file contents (so renaming a seed file does not invalidate, editing does);
  - the model fingerprint (config.json hash + weights file size);
  - the seed mode ("auto" or an explicit CLI override).

Format reference: docs/reference/manifest_format.md
"""

import hashlib
import json
import os
import tempfile
import time
from pathlib import Path

MANIFEST_NAME = "manifest.json"
MANIFEST_SCHEMA_VERSION = 1
KEY_SCHEMA_VERSION = 1
STAGING_DIR = ".staging"

_AUDIO_KWARGS = ("prompt_wav_path", "reference_wav_path")


_SHA_CACHE: dict[tuple, str] = {}


def file_sha256(path: str | Path) -> str:
    """SHA-256 of a file's bytes, memoised by (path, size, mtime)."""
    p = Path(path)
    st = p.stat()
    memo_key = (str(p.resolve()), st.st_size, st.st_mtime_ns)
    if memo_key not in _SHA_CACHE:
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        _SHA_CACHE[memo_key] = h.hexdigest()
    return _SHA_CACHE[memo_key]


def model_fingerprint(model_path: str | Path) -> str:
    """Cheap identifier of the model weights, computed without loading them.

    Uses sha256(config.json) plus the byte size of model.safetensors. Hashing
    the multi-GB weights on every run would cost more than it protects.
    Returns "unknown" when the path is not a model directory (e.g. in tests).
    """
    p = Path(model_path)
    cfg = p / "config.json"
    if not cfg.is_file():
        return "unknown"
    weights = p / "model.safetensors"
    size = weights.stat().st_size if weights.is_file() else 0
    return f"cfg-{file_sha256(cfg)[:16]}-w{size}"


def voxcpm_version() -> str | None:
    try:
        from importlib.metadata import version

        return version("voxcpm")
    except Exception:
        return None


def segment_key(gen_kwargs: dict, model_id: str, seed_override: int | None = None) -> str:
    """Content hash that decides whether a cached segment can be reused."""
    material = {}
    for k, v in sorted(gen_kwargs.items()):
        if k in _AUDIO_KWARGS and v is not None:
            material[k] = "sha256:" + file_sha256(v)
        else:
            material[k] = v
    payload = {
        "key_schema": KEY_SCHEMA_VERSION,
        "generate": material,
        "model": model_id,
        "seed": "auto" if seed_override is None else int(seed_override),
    }
    blob = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def derive_seed(key: str) -> int:
    """Default per-segment seed: first 31 bits of the content key."""
    return int(key[:8], 16) & 0x7FFFFFFF


def attempt_seed(base_seed: int, attempt: int) -> int:
    """Seed for retry / regeneration number `attempt` (0 = the base seed itself).

    Deterministic, so a retried chapter can be reproduced from the manifest.
    """
    if attempt == 0:
        return base_seed
    h = hashlib.sha256(f"{base_seed}:{attempt}".encode()).hexdigest()
    return int(h[:8], 16) & 0x7FFFFFFF


def load_manifest(output_dir: str | Path) -> dict | None:
    path = Path(output_dir) / MANIFEST_NAME
    if not path.is_file():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_manifest(output_dir: str | Path, manifest: dict) -> None:
    """Atomic write (temp file + replace) so a crash never leaves half a manifest."""
    out = Path(output_dir)
    manifest["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    fd, tmp = tempfile.mkstemp(dir=out, prefix=".manifest-", suffix=".json")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    os.replace(tmp, out / MANIFEST_NAME)


def new_manifest(input_path: str, data: dict, sample_rate: int, model_id: str) -> dict:
    return {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "input": Path(input_path).name,
        "title": data.get("title"),
        "chapter": data.get("chapter"),
        "sample_rate": sample_rate,
        "model": {"id": model_id, "voxcpm_version": voxcpm_version()},
        "updated_at": None,
        "segments": [],
    }


def make_entry(index: int, segment: dict, key: str | None, **fields) -> dict:
    """One manifest row. `index` is 1-based, matching the file name prefix."""
    entry = {
        "index": index,
        "role": segment["role"],
        "text": segment["text"],
        "key": key,
        "status": "pending",
        "file": None,
        "origin": None,
        "seed": None,
        "duration_s": None,
        "gen_time_s": None,
        "rtf": None,
        "error": None,
        "metrics": {},  # QA metrics of the chosen take (P3); {} when QA did not run
        "attempts": [],  # every generation take: attempt, seed, gen_time_s, metrics, chosen
    }
    entry.update(fields)
    return entry
