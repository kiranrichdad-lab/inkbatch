"""Stage the public, fixed comparison inputs. No credentials or cloud compute."""

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlparse
from urllib.request import Request, urlopen

FILES = json.loads(Path(__file__).with_name("sources.json").read_text())


def verify(path, length, digest):
    if (
        path.stat().st_size != length
        or hashlib.sha256(path.read_bytes()).hexdigest() != digest
    ):
        raise ValueError(f"Unexpected size or SHA-256 for {path}")


def check(root, tag=None):
    for name, (_, length, checksum) in FILES.items():
        if tag and "/" in name and not name.startswith(tag + "/"):
            continue
        p = root / name
        if checksum == "sparse":
            if p.exists():
                raise ValueError(f"Expected omitted zero chunk {name}")
        else:
            verify(p, length, checksum)


def obtain(root, item):
    name, (url, length, checksum) = item
    if checksum == "sparse":
        return
    p = root / name
    parsed = urlparse(url)
    if (
        parsed.scheme != "https"
        or parsed.netloc
        not in {
            "huggingface.co",
            "raw.githubusercontent.com",
            "vesuvius-challenge-open-data.s3.amazonaws.com",
        }
        or Path(name).is_absolute()
        or ".." in Path(name).parts
    ):
        raise ValueError(name)
    if p.exists():
        verify(p, length, checksum)
        return
    p.parent.mkdir(exist_ok=True, parents=True)
    for count in range(3):
        try:
            with NamedTemporaryFile(dir=p.parent, delete=False) as tmp:
                f = Path(tmp.name)
                with urlopen(
                    Request(url, headers={"User-Agent": "InkBatch/1.0"}), timeout=90
                ) as response:
                    remaining = length + 1
                    while remaining:
                        chunk = response.read(min(1024 * 1024, remaining))
                        if not chunk:
                            break
                        tmp.write(chunk)
                        remaining -= len(chunk)
            verify(f, length, checksum)
            f.replace(p)
            return
        except (OSError, ValueError):
            if count == 2:
                raise
            time.sleep(2**count)
        finally:
            if "f" in locals():
                f.unlink(missing_ok=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("--verify-only", action="store_true")
    p.add_argument("--workers", type=int, default=5)
    p.add_argument(
        "--only", choices=sorted({k.split("/")[0] for k in FILES if "/" in k})
    )
    args = p.parse_args()
    selected = {
        k: v
        for k, v in FILES.items()
        if not args.only or "/" not in k or k.startswith(args.only + "/")
    }
    if not args.verify_only:
        with ThreadPoolExecutor(min(12, max(args.workers, 1))) as jobs:
            for n, _ in enumerate(
                jobs.map(lambda pair: obtain(args.data, pair), selected.items()), 1
            ):
                if n % 50 == 0:
                    print(f"{n}/{len(selected)} manifest entries complete", flush=True)
    check(args.data, args.only)
    print("Verified selected files and expected sparse fill locations.")


if __name__ == "__main__":
    main()
