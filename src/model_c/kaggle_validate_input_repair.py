# CELL C10 — VALIDATE MODEL C INPUT REPAIR. GPU inference only; no training or test data.
"""Preserve the target-model prefix within the same 512-token input limit.

Run this cell alone with the original examples.parquet and Model C epoch-2
best.pt attached. Keeps the original current-prompt head/tail policy.
"""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer


def encode_input(tokenizer, model_id, model_text, current_prompt):
    prefix = 'Target model: ' + str(model_id) + '\n'
    prompt = str(current_prompt or '')
    if len(tokenizer.encode(prefix + prompt, add_special_tokens=True, verbose=False)) > 512:
        ids = tokenizer.encode(prompt, add_special_tokens=False, verbose=False)
        prompt = tokenizer.decode(ids[:245] + ids[-245:], skip_special_tokens=True)
        text = prefix + prompt
    else:
        text = prefix + str(model_text or '')
    full = tokenizer.encode(text, add_special_tokens=False, verbose=False)
    prefix_ids = tokenizer.encode(prefix, add_special_tokens=False, verbose=False)
    assert full[:len(prefix_ids)] == prefix_ids
    room = 512 - tokenizer.num_special_tokens_to_add(pair=False) - len(prefix_ids)
    assert room > 0
    body = full[len(prefix_ids):]
    content = prefix_ids + body[-room:]
    # DistilBERT's single-sequence layout is [CLS] content [SEP]. Construct it
    # explicitly; tokenizer helper availability differs across Transformers versions.
    assert tokenizer.num_special_tokens_to_add(pair=False) == 2
    ids = [tokenizer.cls_token_id] + content + [tokenizer.sep_token_id]
    assert len(ids) <= 512
    changed = content != full[-510:]
    return {'input_ids': ids, 'attention_mask': [1] * len(ids)}, changed


def run_validation():
    assert torch.cuda.is_available(), 'Enable a GPU for C10 validation inference'
    inputs = Path('/kaggle/input')
    preferred = Path('/kaggle/input/datasets/omarbdjh/filess')
    candidates = list(preferred.rglob('examples.parquet')) or list(inputs.rglob('examples.parquet'))
    assert len(candidates) == 1, f'Attach one original examples.parquet; found {candidates}'
    data = candidates[0]
    main = pd.read_parquet(data, columns=['sample_id', 'split', 'model_id', 'model_text', 'current_prompt', 'length_class'])
    frame = main.loc[main.split.eq('validation')].reset_index(drop=True)
    del main
    assert len(frame) == 208508
    eligible = []
    for path in inputs.rglob('best.pt'):
        if path.stat().st_size < 200_000_000:
            continue
        state = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
        if state.get('epoch') == 2 and state.get('train_indices_hash') == 'e1e702d2ce0581f6ed8c98f1ae156d5737a8c9f2fcd3398d4a2720e0702e6f9a':
            eligible.append(path)
        del state
    assert eligible, 'Attach original Model C epoch-2 best.pt; do not use Model D best.pt'
    checkpoint = eligible[0]
    out = Path('/kaggle/working/model_c_input_repair_validation')
    out.mkdir(exist_ok=True)
    h = hashlib.sha256()
    with checkpoint.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    sample_ids = frame.sample_id.to_numpy(dtype=str)
    manifest = {'version': 'C10_prefix_reservation_v1', 'checkpoint_sha256': h.hexdigest(),
                'sample_ids_sha256': hashlib.sha256('\n'.join(sample_ids).encode()).hexdigest(),
                'rows': len(frame), 'split': 'validation', 'max_tokens': 512}
    manifest_path = out / 'input_repair_manifest.json'
    if manifest_path.exists():
        assert json.loads(manifest_path.read_text()) == manifest, 'Output belongs to a different run'
    manifest_path.write_text(json.dumps(manifest, indent=2))
    recovery_roots = [out]
    for path in inputs.rglob('input_repair_manifest.json'):
        if json.loads(path.read_text()) == manifest:
            recovery_roots.append(path.parent)
    model_name = 'distilbert/distilbert-base-uncased'
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.truncation_side = 'left'
    config = AutoConfig.from_pretrained(model_name, num_labels=3)
    net = AutoModelForSequenceClassification.from_config(config)
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False, mmap=True)
    net.load_state_dict(saved['model'])
    del saved
    net.to('cuda').eval()
    print('C10_START',len(frame),'validation rows','checkpoint',str(checkpoint),flush=True)
    print('C10_BASELINE','original Model C epoch 2 macro_f1',0.5695116333185405,flush=True)
    probabilities = []
    changed_total = 0
    for start in range(0, len(frame), 4096):
        stop = min(start + 4096, len(frame))
        filename = f'part_{start:06d}_{stop:06d}.npz'
        found = next((root / filename for root in recovery_roots if (root / filename).exists()), None)
        if found:
            with np.load(found) as z:
                assert np.array_equal(z['sample_ids'], sample_ids[start:stop])
                p = z['probabilities']
                changed = int(z['changed_inputs'])
            print('C10_RESUME_PART',start,stop,flush=True)
        else:
            chunk, changed = [], 0
            with torch.inference_mode():
                for offset in range(start, stop, 32):
                    rows = frame.iloc[offset:min(offset + 32, stop)]
                    encoded = []
                    for row in rows.itertuples(index=False):
                        item, differs = encode_input(tokenizer, row.model_id, row.model_text, row.current_prompt)
                        encoded.append(item)
                        changed += int(differs)
                    batch = tokenizer.pad(encoded, padding=True, return_tensors='pt').to('cuda')
                    with torch.autocast(device_type='cuda', dtype=torch.float16):
                        logits = net(**batch).logits
                    chunk.append(logits.float().softmax(1).cpu().numpy())
            p = np.concatenate(chunk)
            temporary = out / (filename + '.tmp')
            with temporary.open('wb') as stream:
                np.savez_compressed(stream, sample_ids=sample_ids[start:stop], probabilities=p, changed_inputs=changed)
            temporary.replace(out / filename)
            print('C10_SAVED',filename,'changed_inputs',changed,flush=True)
        assert p.shape == (stop - start, 3) and np.isfinite(p).all()
        assert np.allclose(p.sum(1), 1, atol=1e-6)
        probabilities.append(p)
        changed_total += changed
    p = np.concatenate(probabilities)
    y = frame.length_class.to_numpy(dtype=np.int64)
    pred = p.argmax(1)
    precision, recall, f1, support = precision_recall_fscore_support(y, pred, labels=[0, 1, 2], zero_division=0)
    result = {'rows': len(y), 'changed_inputs': changed_total, 'accuracy': float(accuracy_score(y, pred)),
              'macro_f1': float(f1.mean()), 'precision': precision.tolist(), 'recall': recall.tolist(),
              'class_f1': f1.tolist(), 'class_support': support.tolist(),
              'confusion_matrix': confusion_matrix(y, pred, labels=[0, 1, 2]).tolist(),
              'note': 'Same Model C epoch-2 weights; corrected prefix budgeting; development validation only; no retraining.'}
    np.savez_compressed(out / 'validation_predictions.npz', sample_ids=sample_ids, labels=y, probabilities=p)
    (out / 'metrics.json').write_text(json.dumps(result, indent=2))
    print('C10_INPUT_REPAIR_COMPLETE',json.dumps(result),flush=True)


if __name__ == '__main__':
    run_validation()
