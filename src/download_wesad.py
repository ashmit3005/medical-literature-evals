"""
WESAD Dataset Downloader
========================
Downloads the WESAD (Wearable Stress and Affect Detection) dataset.

Sources tried in order:
  1. University of Siegen Sciebo (original host)
  2. Manual fallback instructions (Kaggle)

Output: data/raw/WESAD/ with per-subject directories (S2–S17)
"""

import os
import sys
import zipfile
import logging
import hashlib
import time
from pathlib import Path
from urllib.request import urlretrieve
from urllib.error import URLError

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
WESAD_DIR = RAW_DIR / "WESAD"
ZIP_PATH = RAW_DIR / "WESAD.zip"

SCIEBO_URL = "https://uni-siegen.sciebo.de/s/HGdUkoNlW1Ub0Gx/download"

EXPECTED_SUBJECTS = [f"S{i}" for i in range(2, 18) if i != 12]  # S12 excluded in original


class _DownloadProgress:
    """Callback for urlretrieve that logs download progress."""

    def __init__(self):
        self._last_log = 0

    def __call__(self, block_num: int, block_size: int, total_size: int):
        downloaded = block_num * block_size
        if total_size > 0:
            pct = downloaded / total_size * 100
            mb_down = downloaded / 1e6
            mb_total = total_size / 1e6
            now = time.time()
            if pct - self._last_log >= 5 or pct >= 100:
                log.info(f"  {pct:5.1f}%  ({mb_down:.0f} / {mb_total:.0f} MB)")
                self._last_log = pct
        else:
            mb_down = downloaded / 1e6
            now = time.time()
            if now - self._last_log >= 5:
                log.info(f"  {mb_down:.0f} MB downloaded (total size unknown)")
                self._last_log = now


def _download_from_sciebo() -> bool:
    log.info(f"Attempting download from Sciebo: {SCIEBO_URL}")
    try:
        urlretrieve(SCIEBO_URL, str(ZIP_PATH), _DownloadProgress())
        log.info(f"Download complete: {ZIP_PATH} ({ZIP_PATH.stat().st_size / 1e9:.2f} GB)")
        return True
    except (URLError, OSError) as e:
        log.warning(f"Sciebo download failed: {e}")
        if ZIP_PATH.exists():
            ZIP_PATH.unlink()
        return False


def _extract_zip():
    log.info(f"Extracting {ZIP_PATH} → {RAW_DIR}")
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        members = zf.namelist()
        log.info(f"  Archive contains {len(members)} entries")
        zf.extractall(RAW_DIR)
    log.info("Extraction complete.")


def _verify_dataset() -> bool:
    log.info("Verifying dataset structure...")
    found = []
    missing = []
    for subj in EXPECTED_SUBJECTS:
        pkl = WESAD_DIR / subj / f"{subj}.pkl"
        if pkl.exists():
            size_mb = pkl.stat().st_size / 1e6
            found.append(subj)
            log.info(f"  ✓ {subj}.pkl  ({size_mb:.1f} MB)")
        else:
            missing.append(subj)
            log.warning(f"  ✗ {subj}.pkl  MISSING")

    log.info(f"Found {len(found)}/{len(EXPECTED_SUBJECTS)} subjects")
    if missing:
        log.warning(f"Missing subjects: {missing}")
    return len(found) >= 10  # at least 10 subjects is usable


def download():
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    if WESAD_DIR.exists() and any(WESAD_DIR.rglob("*.pkl")):
        pkl_count = len(list(WESAD_DIR.rglob("*.pkl")))
        log.info(f"WESAD directory already exists with {pkl_count} pkl files. Verifying...")
        if _verify_dataset():
            log.info("Dataset already downloaded and verified. Skipping download.")
            return True
        log.warning("Dataset incomplete. Re-downloading...")

    downloaded = False
    if ZIP_PATH.exists():
        log.info(f"Zip already exists at {ZIP_PATH}, skipping download.")
        downloaded = True
    else:
        downloaded = _download_from_sciebo()

    if not downloaded:
        log.error(
            "\n"
            "═══════════════════════════════════════════════════════════════\n"
            "  AUTOMATIC DOWNLOAD FAILED\n"
            "═══════════════════════════════════════════════════════════════\n"
            "  Please download the WESAD dataset manually:\n"
            "\n"
            "  Option 1 (Kaggle):\n"
            "    https://www.kaggle.com/datasets/orvile/wesad-wearable-stress-affect-detection-dataset\n"
            "    Download and extract to: data/raw/WESAD/\n"
            "\n"
            "  Option 2 (Direct link in browser):\n"
            "    https://uni-siegen.sciebo.de/s/HGdUkoNlW1Ub0Gx/download\n"
            "    Save as data/raw/WESAD.zip, then re-run this script.\n"
            "═══════════════════════════════════════════════════════════════"
        )
        return False

    _extract_zip()

    if _verify_dataset():
        log.info("Cleaning up zip file...")
        ZIP_PATH.unlink(missing_ok=True)
        log.info("WESAD dataset ready.")
        return True
    else:
        log.error("Verification failed after extraction.")
        return False


if __name__ == "__main__":
    success = download()
    sys.exit(0 if success else 1)
