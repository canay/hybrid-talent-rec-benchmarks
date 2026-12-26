# -*- coding: utf-8 -*-
"""Fetches the occupations of ESCO 1.1.2 with their essential skills from the service of the European Commission. goal_prep.py reads the skills from these pages.

python get_esco.py      writes data/esco_v1.1.2/full/page_000.json to page_060.json and goes on where it stopped
"""
import json
import os
import time
import urllib.parse
import urllib.request
from pathlib import Path

TO = Path(os.environ.get("HCF_DATA", str(Path(__file__).resolve().parent))) / "esco_v1.1.2/full"
SIZE = 50


def read(page):
    """One page of fifty occupations. The service counts its offset in pages."""
    q = urllib.parse.urlencode({"type": "occupation", "language": "en", "limit": SIZE, "offset": page, "full": "true", "selectedVersion": "v1.1.2"})
    for k in range(5):
        try:
            b = urllib.request.urlopen(urllib.request.Request(f"https://ec.europa.eu/esco/api/search?{q}", headers={"Accept": "application/json", "User-Agent": "Mozilla/5.0 (compatible; research-data/1.0)"}), timeout=90).read()
            json.loads(b)
            return b
        except (OSError, ValueError) as e:
            print("page", page, "trial", k + 1, type(e).__name__, flush=True)
            time.sleep(3 * (k + 1))
    raise SystemExit("a page could not be read")


if __name__ == "__main__":
    TO.mkdir(parents=True, exist_ok=True)
    page, total = 0, None
    while total is None or page * SIZE < total:
        f = TO / f"page_{page:03d}.json"
        if not f.exists():
            f.write_bytes(read(page))
            time.sleep(0.2)
        total = json.loads(f.read_bytes())["total"]
        page += 1
    print("occupations", total, "pages", page)
