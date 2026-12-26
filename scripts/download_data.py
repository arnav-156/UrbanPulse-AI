"""Usage: python scripts/download_data.py [--pilot]"""

import sys

from urbanpulse.config import load_config
from urbanpulse.ingestion import download

if __name__ == "__main__":
    pilot = [load_config()["data"]["pilot_month"]] if "--pilot" in sys.argv else None
    m = download(pilot)
    print(f"{len(m)} files, {sum(e['bytes'] for e in m.values()) / 1e6:.0f} MB verified")
