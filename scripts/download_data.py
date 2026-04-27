"""
download_data.py — Download the Supply Chain dataset from Kaggle.

Usage:
    python scripts/download_data.py

Requires KAGGLE_USERNAME and KAGGLE_KEY in .env file at project root.
"""

import os
import sys
import zipfile
import subprocess
from pathlib import Path
from dotenv import load_dotenv

# Load credentials from .env at project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

sys.path.insert(0, str(PROJECT_ROOT))
from src.config import RAW_DATA_DIR, KAGGLE_DATASET, KAGGLE_FILENAME


def download_dataset():
    """Download dataset using Kaggle CLI."""
    username = os.getenv("KAGGLE_USERNAME")
    key      = os.getenv("KAGGLE_KEY")

    if not username or not key:
        raise EnvironmentError(
            "KAGGLE_USERNAME and KAGGLE_KEY must be set in .env"
        )

    # Set kaggle env vars for subprocess
    env = os.environ.copy()
    env["KAGGLE_USERNAME"] = username
    env["KAGGLE_KEY"]      = key

    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    print(f"[download] Downloading: {KAGGLE_DATASET}")
    print(f"[download] Target dir:  {RAW_DATA_DIR}")

    result = subprocess.run(
        [
            "kaggle", "datasets", "download",
            "-d", KAGGLE_DATASET,
            "-p", str(RAW_DATA_DIR),
            "--unzip"
        ],
        env=env,
        capture_output=True,
        text=True
    )

    if result.returncode != 0:
        print("[download] STDERR:", result.stderr)
        raise RuntimeError(f"Kaggle download failed:\n{result.stderr}")

    print(result.stdout)

    # Verify file exists
    raw_file = RAW_DATA_DIR / KAGGLE_FILENAME
    if not raw_file.exists():
        # Try finding any CSV in raw dir
        csvs = list(RAW_DATA_DIR.glob("*.csv"))
        if csvs:
            print(f"[download] Found CSV: {csvs[0].name}")
            if csvs[0].name != KAGGLE_FILENAME:
                csvs[0].rename(RAW_DATA_DIR / KAGGLE_FILENAME)
                print(f"[download] Renamed to {KAGGLE_FILENAME}")
        else:
            raise FileNotFoundError(f"Expected {raw_file} but not found. Check Kaggle output above.")

    size = (RAW_DATA_DIR / KAGGLE_FILENAME).stat().st_size / 1024
    print(f"[download] SUCCESS: {KAGGLE_FILENAME} ({size:.1f} KB)")


if __name__ == "__main__":
    download_dataset()
