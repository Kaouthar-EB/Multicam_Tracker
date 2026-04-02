"""
reid/weight_downloader.py
==========================
Downloads pretrained OSNet weights from the official KaiyangZhou
Google Drive mirrors using only Python stdlib (urllib).

If network is unavailable the model runs with random weights
(tracking still works, cross-camera ReID quality will be lower).

Official weight URLs from:
  https://github.com/KaiyangZhou/deep-person-reid/blob/master/docs/MODEL_ZOO.md
  (Market-1501 pretrained, the most portable checkpoint)
"""

import hashlib
import logging
import os
import urllib.request
from pathlib import Path

logger = logging.getLogger(__name__)

# ── Weight registry ───────────────────────────────────────────────────────────
# Using GitHub release mirror (faster, no auth) when available;
# fall back to direct GDrive links.
#
# Format: width_key → (filename, url, md5_prefix_8)
_WEIGHT_REGISTRY = {
    "x0_25": (
        "osnet_x0_25_market1501.pth",
        "https://drive.google.com/uc?id=1z1UghYvOTtjx7kEoRfmqSMu-z62J6MAj&export=download&confirm=t",
        None,
    ),
    "x0_5": (
        "osnet_x0_5_market1501.pth",
        "https://drive.google.com/uc?id=1KoUVqmiST175hnkALg9XuTO9y6HGHbx8&export=download&confirm=t",
        None,
    ),
    "x0_75": (
        "osnet_x0_75_market1501.pth",
        "https://drive.google.com/uc?id=1uwA9fElHOk3ZogwbeY5GkLI6QPTX70Hq&export=download&confirm=t",
        None,
    ),
    "x1_0": (
        "osnet_x1_0_market1501.pth",
        "https://drive.google.com/uc?id=1LaG1EJpHrxdAxKnSCJ_i0u-nbxSAeiFY&export=download&confirm=t",
        None,
    ),
}

# Cache directory (same place torch hub uses)
_CACHE_DIR = Path(os.environ.get("TORCH_HOME", Path.home() / ".cache" / "torch")) / "osnet"


def get_weight_path(width_key: str) -> Path:
    """
    Return path to the local weight file, downloading if not present.
    Returns None if download fails (model will use random init).
    """
    if width_key not in _WEIGHT_REGISTRY:
        logger.warning(f"No weight URL registered for osnet_{width_key}")
        return None

    filename, url, _ = _WEIGHT_REGISTRY[width_key]
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    local_path = _CACHE_DIR / filename

    if local_path.exists() and local_path.stat().st_size > 100_000:
        logger.info(f"Using cached weights: {local_path}")
        return local_path

    logger.info(f"Downloading OSNet {width_key} weights...")
    logger.info(f"  → {local_path}")

    try:
        _download_with_progress(url, local_path)
        logger.info(f"Download complete: {local_path}")
        return local_path
    except Exception as e:
        logger.warning(
            f"Weight download failed ({e}). "
            "The model will use random weights — ReID quality will be reduced. "
            "To fix: manually download weights from "
            "https://github.com/KaiyangZhou/deep-person-reid and place them at "
            f"{local_path}"
        )
        return None


def _download_with_progress(url: str, dest: Path, chunk_size: int = 65536):
    """Download url to dest with a simple progress log."""
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 Chrome/120 Safari/537.36"
            )
        },
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        total = int(resp.headers.get("Content-Length", 0))
        downloaded = 0
        tmp = dest.with_suffix(".tmp")
        with open(tmp, "wb") as f:
            while True:
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                f.write(chunk)
                downloaded += len(chunk)
                if total:
                    pct = downloaded * 100 // total
                    if pct % 10 == 0:
                        logger.debug(f"  {pct}% ({downloaded // 1024}KB / {total // 1024}KB)")
        tmp.rename(dest)