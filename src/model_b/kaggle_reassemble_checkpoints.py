"""Reassemble and verify the 29 uploaded corrected chunks in Kaggle."""

import shutil
from pathlib import Path
import zipfile

import numpy as np
import pyarrow.parquet as pq


PARTS = Path("/kaggle/working/model_b_parts")
OUT = Path("/kaggle/working/model_b_corrected_chunks")
DATA = Path("/kaggle/input/datasets/omarbinh/dataset-and-chunks/examples.parquet")
OUT.mkdir(exist_ok=True)
ids = pq.read_table(DATA, columns=["sample_id"])["sample_id"].to_pylist()

for index in range(29):
    first = index * 50_000
    last = first + 50_000
    name = f"chunk_{first:07d}_{last:07d}.npz"
    destination = OUT / name
    if not destination.exists():
        pieces = sorted(PARTS.glob(name + ".part_*"))
        if len(pieces) != 10:
            raise RuntimeError(f"Expected 10 pieces for {name}, found {len(pieces)}")
        temporary = destination.with_suffix(".restoring")
        with temporary.open("wb") as output:
            for piece in pieces:
                with piece.open("rb") as source:
                    shutil.copyfileobj(source, output)
        temporary.replace(destination)
    if not zipfile.is_zipfile(destination):
        raise RuntimeError(f"Invalid archive: {name}")
    with np.load(destination) as archive:
        assert archive["embeddings"].shape == (50_000, 768)
        assert np.array_equal(archive["sample_ids"].astype(str), ids[first:last])
        assert np.isfinite(archive["embeddings"]).all()
    print("RESTORED", name, flush=True)

print("RESTORED 29 CORRECTED CHUNKS", flush=True)
