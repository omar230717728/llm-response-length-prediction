"""Publish completed Model B artifacts as private Kaggle dataset versions.

Run only after all 30 corrected chunks and training outputs are verified.
"""

from pathlib import Path

import kagglehub
import numpy as np


CHUNKS = Path("/kaggle/working/model_b_corrected_chunks")
TRAINING = Path("/kaggle/working/model_b_training")

files = sorted(CHUNKS.glob("chunk_*.npz"))
assert len(files) == 30, f"Expected 30 corrected chunks, found {len(files)}"
expected_start = 0
for path in files:
    start, end = map(int, path.stem.split("_")[1:])
    assert start == expected_start and end > start
    with np.load(path) as data:
        assert data["embeddings"].shape == (end - start, 768)
        assert len(data["sample_ids"]) == end - start
        assert np.isfinite(data["embeddings"]).all()
    expected_start = end
assert expected_start == 1_480_803
assert (TRAINING / "validation_metrics.json").exists()
assert (TRAINING / "B1_embedding.joblib").exists()
assert (TRAINING / "B2_embedding_metadata.joblib").exists()

kagglehub.dataset_upload(
    "omarbinh/model-b-corrected-embeddings", str(CHUNKS),
    version_notes="Full 1,480,803-row DistilBERT input embeddings, tokenizer budget corrected",
)
print("PUBLISHED corrected embeddings", flush=True)
kagglehub.dataset_upload(
    "omarbinh/model-b-training-results", str(TRAINING),
    version_notes="Full-data B1 and B2 models, validation predictions and metrics",
)
print("PUBLISHED training results", flush=True)
