"""Resumable frozen Qwen3 prompt features for a controlled Model B comparison."""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

DATA = Path('/kaggle/input/datasets/omarbinh/dataset-and-chunks/examples.parquet')
OUT = Path('/kaggle/working/model_b_qwen_probe')
OUT.mkdir(exist_ok=True)
MODEL = 'Qwen/Qwen3-0.6B'
SEED = 42
CHUNK = 2000
BATCH = 8
MAX_TOKENS = 512

frame = pd.read_parquet(DATA, columns=['sample_id','model_text','length_class','split'])
rng = np.random.default_rng(SEED)
train = np.flatnonzero(frame.split.to_numpy() == 'train')
valid = np.flatnonzero(frame.split.to_numpy() == 'validation')
classes = frame.length_class.to_numpy()

def choose(indices, majority, medium):
    a = rng.choice(indices[classes[indices] == 0], majority, replace=False)
    b = rng.choice(indices[classes[indices] == 1], medium, replace=False)
    c = indices[classes[indices] == 2]  # retain every rare long example
    return np.sort(np.concatenate((a,b,c)))

selected = np.sort(np.concatenate((choose(train,35000,15000),
                                   choose(valid,7000,3000))))
manifest = {'model':MODEL,'seed':SEED,'max_tokens':MAX_TOKENS,
            'train_rows':int(np.isin(selected,train).sum()),
            'validation_rows':int(np.isin(selected,valid).sum()),
            'long_train_rows':int(np.isin(selected,train[classes[train] == 2]).sum()),
            'long_validation_rows':int(np.isin(selected,valid[classes[valid] == 2]).sum())}
(OUT/'manifest.json').write_text(json.dumps(manifest,indent=2))
print('SELECTED',manifest,flush=True)

tok = AutoTokenizer.from_pretrained(MODEL)
tok.padding_side = 'right'
device = 'cuda' if torch.cuda.is_available() else 'cpu'
assert device == 'cuda', 'Use a Kaggle GPU for this extraction'
net = AutoModel.from_pretrained(MODEL, torch_dtype=torch.float16).to(device).eval()
for p in net.parameters(): p.requires_grad_(False)

for start in range(0,len(selected),CHUNK):
    idx = selected[start:start+CHUNK]
    dest = OUT/f'part_{start:06d}_{start+len(idx):06d}.npz'
    if dest.exists():
        with np.load(dest) as saved:
            assert np.array_equal(saved['indices'],idx)
            assert saved['embeddings'].shape == (len(idx),net.config.hidden_size)
        print('VERIFIED',dest.name,flush=True)
        continue
    t0 = time.time()
    parts = []
    with torch.inference_mode():
        for offset in range(0,len(idx),BATCH):
            text = frame.model_text.iloc[idx[offset:offset+BATCH]].tolist()
            enc = tok(text, padding=True, truncation=True,max_length=MAX_TOKENS,
                      return_tensors='pt').to(device)
            hidden = net(**enc).last_hidden_state
            last = enc.attention_mask.sum(1)-1
            pooled = hidden[torch.arange(len(last),device=device),last]
            parts.append(pooled.float().cpu().numpy())
    values = np.concatenate(parts)
    assert np.isfinite(values).all()
    temp = dest.with_suffix('.tmp.npz')
    np.savez(temp,indices=idx,sample_ids=frame.sample_id.iloc[idx].to_numpy(dtype=str),
             embeddings=values.astype(np.float16))
    temp.replace(dest)
    print('SAVED',dest.name,'seconds',round(time.time()-t0,1),flush=True)
print('PROBE_EXTRACTION_COMPLETE',len(selected),flush=True)
