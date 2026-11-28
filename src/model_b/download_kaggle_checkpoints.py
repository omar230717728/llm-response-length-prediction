"""Copy Kaggle working chunks through the active Jupyter server's contents API.

The temporary URL file contains a session token. Keep it outside the repository.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import time
from urllib.parse import parse_qs, urlsplit
import zipfile

import requests
import truststore


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--follow", action="store_true", help="Keep copying new corrected chunks")
    args = parser.parse_args()

    url = urlsplit(args.url_file.read_text(encoding="utf-8").strip())
    if url.scheme != "https" or url.hostname != "kkb-production.jupyter-proxy.kaggle.net":
        raise ValueError("Unexpected Jupyter server URL")
    token = parse_qs(url.query)["token"][0]
    base = f"{url.scheme}://{url.netloc}"
    truststore.inject_into_ssl()
    session = requests.Session()

    while True:
        corrected_count = 0
        for folder in ("model_b_chunks", "model_b_corrected_chunks"):
            count = copy_folder(session, base, token, args.output, folder)
            if folder == "model_b_corrected_chunks":
                corrected_count = count
        if not args.follow or corrected_count == 30:
            break
        time.sleep(60)


def copy_folder(session: requests.Session, base: str, token: str, output: Path, folder: str) -> int:
    response = session.get(
        f"{base}/api/contents/{folder}", params={"token": token}, timeout=30
    )
    response.raise_for_status()
    files = sorted(
        (item for item in response.json()["content"] if re.fullmatch(r"chunk_\d{7}_\d{7}\.npz", item["name"])),
        key=lambda item: item["name"],
    )
    destination = output / folder
    destination.mkdir(parents=True, exist_ok=True)
    print(f"{folder}: {len(files)} files available", flush=True)
    for item in files:
        target = destination / item["name"]
        if target.exists() and target.stat().st_size == item["size"]:
            continue
        partial = target.with_suffix(".download")
        with session.get(
            f"{base}/files/{folder}/{item['name']}",
            params={"token": token},
            stream=True,
            timeout=(30, 180),
        ) as download:
            download.raise_for_status()
            with partial.open("wb") as stream:
                for block in download.iter_content(chunk_size=1024 * 1024):
                    stream.write(block)
        if partial.stat().st_size != item["size"]:
            raise RuntimeError(f"Incomplete download: {item['name']}")
        with zipfile.ZipFile(partial) as archive:
            if archive.testzip() is not None:
                raise RuntimeError(f"Invalid archive: {item['name']}")
        os.replace(partial, target)
        print(f"  saved {target.name}", flush=True)
    return len(files)


if __name__ == "__main__":
    main()
