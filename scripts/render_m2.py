"""Render the M2 poster (M2/poster/poster.html) to the files Canvas asks for.

Writes, next to the HTML's parent folder (M2/):
  * Poster_Sumer_Shinde.png  40 x 27 in landscape at 250 PPI (10000 x 6750 px), DPI tag set
  * Poster_Sumer_Shinde.jpg  same pixels as a JPEG, used if the PNG is over Canvas's 15 MB limit
  * Poster_Sumer_Shinde.pdf  vector PDF, 40 x 27 in

Uses headless Google Chrome (no other dependencies beyond Pillow).

    .venv/bin/python scripts/make_m2_figures.py   # figures first
    python3 scripts/render_m2.py
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image

Image.MAX_IMAGE_PIXELS = None

ROOT = Path(__file__).resolve().parents[1]
HTML = ROOT / "M2" / "poster" / "poster.html"
OUT = ROOT / "M2"
NAME = "Poster_Sumer_Shinde"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
W_IN, H_IN, PPI = 40, 27, 250
LIMIT_MB = 15


def chrome(*args: str) -> None:
    with tempfile.TemporaryDirectory() as profile:
        cmd = [CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--no-first-run",
               "--allow-file-access-from-files", f"--user-data-dir={profile}", *args, HTML.as_uri()]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=600)


def main() -> None:
    css_w, css_h = W_IN * 96, H_IN * 96
    scale = W_IN * PPI / css_w
    raw = OUT / f"{NAME}_raw.png"
    chrome(f"--window-size={css_w},{css_h}", f"--force-device-scale-factor={scale}",
           "--virtual-time-budget=5000", f"--screenshot={raw}")
    im = Image.open(raw).convert("RGB")
    if im.size != (W_IN * PPI, H_IN * PPI):
        sys.exit(f"unexpected screenshot size {im.size}")
    png, jpg = OUT / f"{NAME}.png", OUT / f"{NAME}.jpg"
    im.save(png, dpi=(PPI, PPI), optimize=True)
    im.save(jpg, dpi=(PPI, PPI), quality=92, subsampling=0, optimize=True)
    raw.unlink()
    pdf = OUT / f"{NAME}.pdf"
    chrome("--no-pdf-header-footer", "--virtual-time-budget=5000", f"--print-to-pdf={pdf}")
    for f in (png, jpg, pdf):
        mb = f.stat().st_size / 1e6
        flag = "" if mb < LIMIT_MB or f.suffix == ".pdf" else f"  (over {LIMIT_MB} MB)"
        print(f"{f.relative_to(ROOT)}: {mb:.1f} MB{flag}")
    print(f"{im.size[0]} x {im.size[1]} px = {W_IN} x {H_IN} in at {PPI} PPI")


if __name__ == "__main__":
    main()
