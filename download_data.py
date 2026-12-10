"""Download the current NHTSA recall flat file.

The repository already contains the 10 Dec 2026 snapshot used for every
number on the webpage (data/raw/FLAT_RCL_POST_2010.zip). NHTSA updates the
file daily, so a fresh download will give slightly different results. This
script saves to data/latest/ so the committed snapshot is never overwritten.

Usage:
    python download_data.py
    python run_all.py --data data/latest/FLAT_RCL_POST_2010.zip   (optional)
"""

import sys
import urllib.request
from pathlib import Path

URLS = [
    "https://static.nhtsa.gov/odi/ffdd/rcl/FLAT_RCL_POST_2010.zip",
    "https://static.nhtsa.gov/odi/ffdd/rcl/RCL.txt",
]
OUT = Path(__file__).resolve().parent / "data" / "latest"


def main():
    """Download each file in URLS into data/latest/.

    Args:
        None.

    Returns:
        int: 0 on success, 1 if any download failed.
    """
    OUT.mkdir(parents=True, exist_ok=True)
    ok = True
    for url in URLS:
        dest = OUT / url.rsplit("/", 1)[1]
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "recall-size-research"})
            with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as f:
                f.write(r.read())
            print(f"Saved {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
        except OSError as e:
            ok = False
            print(f"Failed to download {url}: {e}", file=sys.stderr)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
