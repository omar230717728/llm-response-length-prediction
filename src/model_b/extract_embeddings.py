"""Extract frozen DistilBERT mean-pooled embeddings for Model B."""
from __future__ import annotations
import argparse, json, os, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import certifi, truststore
truststore.inject_into_ssl()
os.environ.setdefault("SSL_CERT_FILE", certifi.where())
os.environ.setdefault("REQUESTS_CA_BUNDLE", certifi.where())
from transformers import AutoModel, AutoTokenizer
from src.shared.text_budget import repair_existing_text

MODEL_ID = "distilbert/distilbert-base-uncased"

def extract(df, tokenizer, model, device, batch_size):
    vectors, ids = [], []
    model.eval()
    for start in range(0, len(df), batch_size):
        batch = df.iloc[start:start + batch_size]
        texts = [repair_existing_text(t, p, tokenizer)[0] for t, p in zip(batch.model_text, batch.current_prompt)]
        enc = tokenizer(texts, padding=True, truncation=True, max_length=512, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.inference_mode():
            hidden = model(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        vectors.append(pooled.cpu().numpy().astype("float32"))
        ids.extend(batch.sample_id.tolist())
        if (start // batch_size + 1) % 10 == 0:
            print(f"embedded={min(start + batch_size, len(df)):,}/{len(df):,}", flush=True)
    return np.concatenate(vectors), ids

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--limit", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--output", default="artifacts/model_b/smoke")
    args = ap.parse_args()
    root = Path(args.root)
    df = pd.read_parquet(root / "data/processed/examples.parquet", columns=["sample_id", "model_text", "current_prompt"])
    if args.limit > 0: df = df.head(args.limit)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModel.from_pretrained(MODEL_ID).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    t0 = time.perf_counter()
    vectors, ids = extract(df, tokenizer, model, device, args.batch_size)
    elapsed = time.perf_counter() - t0
    if vectors.shape != (len(df), 768): raise AssertionError(vectors.shape)
    if not np.isfinite(vectors).all(): raise AssertionError("non-finite embedding")
    out = root / args.output; out.mkdir(parents=True, exist_ok=True)
    np.save(out / "embeddings.npy", vectors)
    pd.Series(ids, name="sample_id").to_csv(out / "sample_ids.csv", index=False)
    meta = {"model_id": MODEL_ID, "device": str(device), "rows": len(df), "dimension": 768, "batch_size": args.batch_size, "seconds": elapsed, "examples_per_second": len(df) / elapsed, "pooling": "attention-mask-aware mean over non-padding tokens", "weights_frozen": True}
    (out / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))

if __name__ == "__main__": main()
