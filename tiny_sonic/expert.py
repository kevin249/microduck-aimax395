"""Download the exact official expert used for the V1 demonstration data."""
import argparse
import hashlib
from pathlib import Path
import urllib.request

URL = "https://huggingface.co/pollen-robotics/microduck-policies/resolve/main/velstand.onnx"
SHA256 = "ce894d30b3343036d499bfac1102bdaa58d59a21c1b58401ecb70fb6a2f63e0a"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    path = args.output
    if path.exists():
        data = path.read_bytes()
    else:
        with urllib.request.urlopen(URL, timeout=30) as response:
            data = response.read(2_000_000)
    if hashlib.sha256(data).hexdigest() != SHA256:
        parser.error("expert SHA-256 mismatch; use the known velstand artifact, not a newer replacement")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(".tmp")
        temp.write_bytes(data)
        temp.replace(path)
    print(f"Verified official expert: {path}")


if __name__ == "__main__":
    main()