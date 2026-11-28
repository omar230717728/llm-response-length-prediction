"""Prepare the full pinned LMSYS-Chat-1M release."""
from __future__ import annotations
import argparse, hashlib, json, math, os, re, sys, unicodedata
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
import certifi
sys.setrecursionlimit(10_000_000)
import truststore
truststore.inject_into_ssl()
os.environ.setdefault("SSL_CERT_FILE", certifi.where())
os.environ.setdefault("REQUESTS_CA_BUNDLE", certifi.where())
import tiktoken
from datasets import load_dataset
from sklearn.model_selection import GroupShuffleSplit
from src.shared.text_budget import budget_text, formatter_tokenizer

DATASET = "lmsys/lmsys-chat-1m"
REVISION = "200748d9d3cddcc9d782887541057aca0b18c5da"
SEED = 42

def canonical(text):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text)).strip()

def stable_hash(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()

def class_for(n):
    if 1 <= n <= 256: return 0
    if 257 <= n <= 768: return 1
    if n >= 769: return 2
    raise ValueError(n)

def serialize(messages):
    return "\n".join(f"{m['role'].upper()}: {m['content']}" for m in messages)

def tok(enc, text):
    return enc.encode(text, disallowed_special=())

def examples_from_row(row, enc, encoder_tokenizer):
    conversation = row.get("conversation")
    if not isinstance(conversation, list): return []
    messages = []
    for m in conversation:
        if not isinstance(m, dict): continue
        role, content = m.get("role"), m.get("content")
        if role in {"system", "user", "assistant"} and isinstance(content, str) and content.strip() and content != "<noinput>":
            messages.append({"role": role, "content": content})
    out = []
    for i, target in enumerate(messages):
        if target["role"] != "assistant" or i == 0 or messages[i - 1]["role"] != "user": continue
        prefix, current = messages[:i], messages[i - 1]["content"]
        target_tokens = len(tok(enc, target["content"]))
        if not target_tokens: continue
        full_text = serialize(prefix)
        model_text, truncated = budget_text(prefix[:-1], current, encoder_tokenizer)
        conv_id = str(row.get("conversation_id", ""))
        input_key = stable_hash(canonical(full_text))
        out.append({
            "sample_id": f"{REVISION[:12]}:{conv_id}:{i}", "conversation_id": conv_id,
            "group_id": stable_hash(conv_id), "input_key": input_key, "model_id": str(row.get("model", "unknown")),
            "language": str(row.get("language", "unknown")), "current_prompt": current,
            "history_messages": prefix[:-1], "model_text": model_text,
            "turn_index": sum(m["role"] == "user" for m in prefix) - 1,
            "previous_turn_count": sum(m["role"] == "user" for m in prefix[:-1]),
            "prompt_tokens": len(tok(enc, current)), "history_tokens": len(tok(enc, serialize(prefix[:-1]))),
            "input_truncated": truncated, "response_tokens": target_tokens, "length_class": class_for(target_tokens)})
    return out

def numeric_features(df):
    expansion = re.compile(r"\b(explain|detail|detailed|step[- ]by[- ]step|code|essay|list|generate)\b", re.I)
    compression = re.compile(r"\b(summarize|summary|tl;dr|one sentence|brief|short|concise)\b", re.I)
    rows = []
    for _, r in df.iterrows():
        text, words = r.model_text, re.findall(r"\b\w+\b", r.model_text, flags=re.UNICODE)
        rows.append({"sample_id": r.sample_id, "char_count": len(text), "word_count": len(words), "line_count": text.count("\n")+1, "question_count": text.count("?"), "exclamation_count": text.count("!"), "code_marker_count": text.count("`"), "colon_count": text.count(":"), "avg_word_length": float(np.mean([len(w) for w in words])) if words else 0.0, "vocabulary_richness": len(set(w.lower() for w in words))/len(words) if words else 0.0, "expansion_cue": int(bool(expansion.search(text))), "compression_cue": int(bool(compression.search(text))), "turn_index": int(r.turn_index), "previous_turn_count": int(r.previous_turn_count), "prompt_tokens": int(r.prompt_tokens), "history_tokens": int(r.history_tokens), "input_truncated": int(r.input_truncated)})
    return pd.DataFrame(rows)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--output", default="."); args = ap.parse_args()
    root, enc = Path(args.output), tiktoken.get_encoding("cl100k_base")
    encoder_tokenizer = formatter_tokenizer()
    processed, reports = root/"data"/"processed", root/"reports"; processed.mkdir(parents=True, exist_ok=True); reports.mkdir(parents=True, exist_ok=True)
    ds = load_dataset(DATASET, split="train", revision=REVISION, streaming=True)
    rows, source_rows, excluded = [], 0, Counter()
    for row in ds:
        source_rows += 1; made = examples_from_row(row, enc, encoder_tokenizer)
        if not made: excluded["no_valid_user_assistant_pair"] += 1
        rows.extend(made)
        if source_rows % 10000 == 0: print(f"source_rows={source_rows:,} examples={len(rows):,}", flush=True)
    df = pd.DataFrame(rows).drop_duplicates("sample_id").reset_index(drop=True)
    df = df[df.language.str.lower().eq("english")].reset_index(drop=True)
    if df.empty: raise RuntimeError("No examples produced from full dataset")
    # Merge conversations sharing an identical canonical pre-response input.
    parent = {}
    def find(x):
        parent.setdefault(x, x)
        if parent[x] != x: parent[x] = find(parent[x])
        return parent[x]
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb: parent[rb] = ra
    first_by_input = {}
    for conv, inp in df[["group_id", "input_key"]].drop_duplicates().itertuples(index=False):
        if inp in first_by_input: union(conv, first_by_input[inp])
        else: first_by_input[inp] = conv
    df["group_id"] = df.group_id.map(lambda x: find(x))
    groups = df[["group_id"]].drop_duplicates()
    a, b = next(GroupShuffleSplit(n_splits=1, test_size=.15, random_state=SEED).split(groups, groups=groups.group_id))
    trainval, test = groups.iloc[a], set(groups.iloc[b].group_id)
    c, d = next(GroupShuffleSplit(n_splits=1, test_size=.1764705882, random_state=SEED).split(trainval, groups=trainval.group_id))
    tr, va = set(trainval.iloc[c].group_id), set(trainval.iloc[d].group_id)
    df["split"] = df.group_id.map(lambda g: "test" if g in test else "validation" if g in va else "train")
    if df.groupby("group_id").split.nunique().max() != 1: raise AssertionError("group leakage")
    nf = numeric_features(df)
    df.to_parquet(processed/"examples.parquet", index=False); nf.to_parquet(processed/"numeric_features.parquet", index=False)
    df[["sample_id","group_id","split"]].to_csv(processed/"splits.csv", index=False)
    manifest = {"dataset": DATASET, "dataset_revision": REVISION, "source_rows": source_rows, "processed_examples": len(df), "seed": SEED, "target_tokenizer": "cl100k_base", "classification_bins": {"short":[1,256],"medium":[257,768],"long":[769,None]}, "encoder_budget":512, "split_rule":"GroupShuffleSplit by deterministic pre-response group_id", "split_counts":df.split.value_counts().to_dict(), "excluded_source_rows":dict(excluded), "class_counts":df.length_class.value_counts().sort_index().to_dict(), "model_counts":df.model_id.value_counts().to_dict()}
    df = df.drop(columns=["input_key"])
    # Rewrite after removing the internal grouping key.
    df.to_parquet(processed/"examples.parquet", index=False)
    (processed/"manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    report = ["# Full Data Preparation Report", "", f"- Dataset: `{DATASET}`", f"- Revision: `{REVISION}`", f"- Source rows scanned: **{source_rows:,}**", f"- Processed examples: **{len(df):,}**", "", "## Splits", "", df.split.value_counts().to_string(), "", "## Classes", "", df.length_class.value_counts().sort_index().to_string(), "", "## Languages", "", df.language.value_counts().head(20).to_string(), "", "## Target tokens", "", df.response_tokens.describe().to_string(), "", "## Truncation", "", df.input_truncated.value_counts().to_string(), "", "## Exclusions", "", json.dumps(dict(excluded), indent=2), "", "## Acceptance checks", "", f"- Unique sample IDs: `{df.sample_id.is_unique}`", f"- Group leakage: `{df.groupby('group_id').split.nunique().max() == 1}`", f"- Finite numeric features: `{bool(np.isfinite(nf.select_dtypes(include=np.number)).all().all())}`", f"- Model text <= 512 cl100k_base tokens: `{bool((df.model_text.map(lambda x: len(tok(enc, x))) <= 512).all())}`"]
    (reports/"data_report.md").write_text("\n".join(report), encoding="utf-8")
    print(json.dumps(manifest, indent=2))

if __name__ == "__main__": main()
