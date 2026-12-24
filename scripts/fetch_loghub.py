"""
Download the public LogHub 2k samples into data/loghub/ and verify their checksums.

The files are not committed because LogHub distributes them under its own terms.
Once present, ``reset(data_source="loghub", log_source="HDFS")`` uses them instead of
the short format samples bundled in data/.

Usage: python scripts/fetch_loghub.py
"""

import hashlib
import sys
import urllib.request
from pathlib import Path

BASE_URL = "https://raw.githubusercontent.com/logpai/loghub/master"
TARGET = Path(__file__).resolve().parent.parent / "data" / "loghub"
SHA256 = {
    "HDFS": "7c967000980c086ed55fa6544ba4f05fe66d44622795e890c68caf8bbb635035",
    "BGL": "2a819ea540909db682005c9cf948387a40729b5c2e9f19d430e29ce704825496",
    "OpenStack": "025a1bc64ff5b2ef4a4bda6c4ad5c5c5f18478b71cd1ad2b0676e01625629f2f",
    "Apache": "c7efa3eb686e3a96bd2f8f4457b2a7887e9cf2f3649327f1b4e87af841363ce8",
}


def main() -> int:
    """Fetch every dataset. Returns a process exit code."""
    TARGET.mkdir(parents=True, exist_ok=True)
    for name, expected in SHA256.items():
        with urllib.request.urlopen(f"{BASE_URL}/{name}/{name}_2k.log", timeout=60) as response:
            data = response.read()
        actual = hashlib.sha256(data).hexdigest()
        if actual != expected:
            print(f"{name}: checksum mismatch ({actual}), not saved", file=sys.stderr)
            return 1
        path = TARGET / f"{name.lower()}_2k.log"
        path.write_bytes(data)
        print(f"{name}: {len(data.splitlines())} lines -> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
