"""Run in Kaggle with the dataset-and-chunks input; resume from validated chunks."""
import glob
import shutil
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoModel, AutoTokenizer

DATA = Path('/kaggle/input/datasets/omarbinh/dataset-and-chunks')
OLD = Path('/kaggle/working/model_b_chunks')
OUT = Path('/kaggle/working/model_b_corrected_chunks')
OUT.mkdir(exist_ok=True)
CHUNK = 50_000
MODEL = 'distilbert/distilbert-base-uncased'
tok = AutoTokenizer.from_pretrained(MODEL)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
net = AutoModel.from_pretrained(MODEL).to(device).eval()
for p in net.parameters():
    p.requires_grad_(False)


def corrected(text, prompt):
    suffix = 'USER: ' + prompt
    ids = tok.encode(text, add_special_tokens=False)
    if text.endswith(suffix) and len(ids) <= 510:
        return text, False
    current = tok.encode(suffix, add_special_tokens=False)
    if len(current) >= 510:
        head = 255
        selected = current[:head] + current[-255:]
        result = tok.decode(selected, clean_up_tokenization_spaces=False)
        while len(tok.encode(result, add_special_tokens=False)) > 510:
            selected.pop(head)
            result = tok.decode(selected, clean_up_tokenization_spaces=False)
        return result, True
    history = text[:-len(suffix)].rstrip('\n') if text.endswith(suffix) else ''
    history_ids = tok.encode(history, add_special_tokens=False) if history else []
    selected = history_ids[-(510-len(current)):]
    result = tok.decode(selected, clean_up_tokenization_spaces=False) + ('\n' if selected else '') + suffix
    while len(tok.encode(result, add_special_tokens=False)) > 510:
        selected = selected[1:]
        result = tok.decode(selected, clean_up_tokenization_spaces=False) + ('\n' if selected else '') + suffix
    return result, True


def embed(texts, batch_size=16):
    parts = []
    with torch.inference_mode():
        for i in range(0, len(texts), batch_size):
            enc = tok(texts[i:i+batch_size], padding=True, truncation=True,
                      max_length=512, return_tensors='pt')
            enc = {k: v.to(device) for k, v in enc.items()}
            hidden = net(**enc).last_hidden_state
            mask = enc['attention_mask'].unsqueeze(-1)
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)
            parts.append(pooled.float().cpu().numpy())
    return np.concatenate(parts)


corrected_sources = {p.name: p for p in map(Path, glob.glob('/kaggle/input/**/model_b_corrected_chunks/chunk_*.npz', recursive=True))}
sources = {p.name: p for p in map(Path, glob.glob(str(DATA/'**'/'chunk_*.npz'), recursive=True))}
sources.update({p.name: p for p in map(Path, glob.glob('/kaggle/input/**/model_b_chunks/chunk_*.npz', recursive=True))})
sources.update({p.name: p for p in OLD.glob('chunk_*.npz')})
table = pq.read_table(DATA/'examples.parquet', columns=['sample_id', 'model_text', 'current_prompt'])
for start in range(0, len(table), CHUNK):
    row = table.slice(start, CHUNK).to_pydict()
    count = len(row['sample_id'])
    end = start + count
    name = f'chunk_{start:07d}_{end:07d}.npz'
    dest = OUT/name
    if dest.exists():
        with np.load(dest) as z:
            assert z['embeddings'].shape == (count, 768)
            assert np.array_equal(z['sample_ids'].astype(str), row['sample_id'])
        print('VERIFIED', name, flush=True)
        continue
    if name in corrected_sources:
        with np.load(corrected_sources[name]) as z:
            assert z['embeddings'].shape == (count, 768)
            assert np.array_equal(z['sample_ids'].astype(str), row['sample_id'])
        shutil.copy2(corrected_sources[name], dest)
        print('RESTORED', name, flush=True)
        continue
    t0 = time.time()
    fixed = [corrected(t, p) for t, p in zip(row['model_text'], row['current_prompt'])]
    changed = np.array([flag for _, flag in fixed], dtype=bool)
    if name in sources:
        with np.load(sources[name]) as z:
            assert z['embeddings'].shape == (count, 768), name
            assert np.array_equal(z['sample_ids'].astype(str), row['sample_id']), name
            vectors = z['embeddings'].astype('float32')
        indices = np.flatnonzero(changed)
        if len(indices):
            vectors[indices] = embed([fixed[i][0] for i in indices])
    else:
        vectors = embed([value for value, _ in fixed])
    assert np.isfinite(vectors).all()
    temp = dest.with_suffix('.tmp.npz')
    np.savez(temp, embeddings=vectors, sample_ids=np.asarray(row['sample_id']),
             repaired_rows=changed.sum(), encoder=np.array(MODEL))
    temp.replace(dest)
    print('SAVED', name, 'repaired', int(changed.sum()),
          'seconds', round(time.time()-t0, 1), flush=True)
print('COMPLETE', len(table))
