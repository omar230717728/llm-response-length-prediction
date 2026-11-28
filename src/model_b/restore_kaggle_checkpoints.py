"""Upload local Model B chunks in small pieces to an active Kaggle Jupyter server.

Run kaggle_reassemble_checkpoints.py in the Kaggle notebook after this finishes.
"""

from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
import zipfile

import requests
import truststore


PART_SIZE = 16 * 1024 * 1024
FOLDER = "model_b_parts"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url-file", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    args = parser.parse_args()
    url = urlsplit(args.url_file.read_text(encoding="utf-8").strip())
    if url.scheme != "https" or url.hostname != "kkb-production.jupyter-proxy.kaggle.net":
        raise ValueError("Unexpected Jupyter server URL")
    token = parse_qs(url.query)["token"][0]
    base = f"{url.scheme}://{url.netloc}"
    truststore.inject_into_ssl()
    files = sorted(args.source.glob("chunk_*.npz"))
    if len(files) != 29:
        raise RuntimeError(f"Expected 29 saved chunks, found {len(files)}")
    response = requests.put(
        f"{base}/api/contents/{FOLDER}",
        params={"token": token}, json={"type": "directory"}, timeout=30,
    )
    if response.status_code not in (200, 201, 409):
        response.raise_for_status()
    for path in files:
        with zipfile.ZipFile(path) as archive:
            if archive.testzip() is not None:
                raise RuntimeError(f"Corrupt local archive: {path.name}")
        part_count = (path.stat().st_size + PART_SIZE - 1) // PART_SIZE
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [
                pool.submit(upload_part, base, token, path, part_no)
                for part_no in range(part_count)
            ]
            for future in as_completed(futures):
                future.result()
        print(f"uploaded {path.name} ({part_count} parts)", flush=True)


def upload_part(base: str, token: str, path: Path, part_no: int) -> None:
    name = f"{path.name}.part_{part_no:03d}"
    endpoint = f"{base}/api/contents/{FOLDER}/{name}"
    with path.open("rb") as stream:
        stream.seek(part_no * PART_SIZE)
        data = stream.read(PART_SIZE)
    for attempt in range(4):
        remote = requests.get(endpoint, params={"token": token, "content": 0}, timeout=30)
        if remote.ok and remote.json().get("size") == len(data):
            return
        try:
            response = requests.put(
                endpoint, params={"token": token},
                json={"type": "file", "format": "base64", "content": base64.b64encode(data).decode("ascii")},
                timeout=90,
            )
            response.raise_for_status()
            if response.json().get("size") == len(data):
                return
        except requests.RequestException:
            if attempt == 3:
                raise
    raise RuntimeError(f"Could not upload {name}")


if __name__ == "__main__":
    main()
