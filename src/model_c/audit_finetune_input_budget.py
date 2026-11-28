"""Diagnostic audit of C/D input construction; bounded training-only sample.

This checks the original code path, not model accuracy or population prevalence.
Uses the locally cached tokenizer and never reads test labels/predictions.
"""
import json
import importlib.util
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'reports/model_d_evaluation'
spec = importlib.util.spec_from_file_location('input_repair_cell', ROOT / 'src/model_c/kaggle_validate_input_repair.py')
repair_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(repair_module)
tokenizer = AutoTokenizer.from_pretrained('distilbert/distilbert-base-uncased', local_files_only=True)
tokenizer.truncation_side = 'left'
tokenizer.model_max_length = 10**9  # Audit full lengths before modeling actual 512-token truncation.
selected = []
skipped_oversized = 0
for batch in pq.ParquetFile(ROOT / 'data/processed/examples.parquet').iter_batches(
        batch_size=1024, columns=['sample_id', 'split', 'model_id', 'model_text', 'current_prompt', 'length_class']):
    for row in batch.to_pylist():
        if row['split'] != 'train':
            continue
        if max(len(row['model_text']), len(row['current_prompt'])) > 50000:
            skipped_oversized += 1
            continue
        selected.append(row)
        if len(selected) == 1024:
            break
    if len(selected) == 1024:
        break
stats = {'inspected_training_rows': len(selected), 'skipped_texts_over_50000_chars': skipped_oversized,
         'truncated': 0, 'prefix_partly_removed': 0, 'prefix_fully_removed': 0,
         'long_prompt_head_tail_branch': 0, 'class_counts': [0, 0, 0],
         'repaired_rows_checked': 0, 'repaired_rows_changed': 0,
         'examples_with_prefix_loss': []}
for row in selected:
    stats['class_counts'][row['length_class']] += 1
    prefix = 'Target model: ' + str(row['model_id']) + '\n'
    prompt = str(row['current_prompt'] or '')
    if len(tokenizer.encode(prefix + prompt, add_special_tokens=True)) > 512:
        stats['long_prompt_head_tail_branch'] += 1
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        prompt = tokenizer.decode(ids[:245] + ids[-245:], skip_special_tokens=True)
        text = prefix + prompt
    else:
        text = prefix + str(row['model_text'] or '')
    ids = tokenizer.encode(text, add_special_tokens=False)
    prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
    actual = tokenizer(text, truncation=True, max_length=512)['input_ids'][1:-1]
    assert actual == ids[-510:]
    repaired, changed = repair_module.encode_input(tokenizer, row['model_id'], row['model_text'], row['current_prompt'])
    content = repaired['input_ids'][1:-1]
    assert len(repaired['input_ids']) <= 512 and content[:len(prefix_ids)] == prefix_ids
    assert content[-20:] == ids[-20:]
    if len(ids) <= 510:
        assert content == actual and not changed
    stats['repaired_rows_checked'] += 1
    stats['repaired_rows_changed'] += int(changed)
    removed = max(0, len(ids) - 510)
    if removed:
        stats['truncated'] += 1
        key = 'prefix_fully_removed' if removed >= len(prefix_ids) else 'prefix_partly_removed'
        stats[key] += 1
        if len(stats['examples_with_prefix_loss']) < 5:
            stats['examples_with_prefix_loss'].append({
                'sample_id': row['sample_id'], 'model_id': row['model_id'],
                'full_content_tokens': len(ids), 'removed_left_tokens': removed,
                'prefix_tokens': len(prefix_ids), 'prefix_fully_removed': removed >= len(prefix_ids)})
stats['sample_definition'] = 'First 1,024 training rows in stored order, skipping texts above 50,000 characters for bounded diagnostic runtime; not a representative population estimate.'
stats['conclusion_limit'] = 'Identifies lost model-identity input in the existing C/D formatting. Does not establish its causal accuracy cost or guarantee improvement after repair.'
(OUT / 'input_budget_audit.json').write_text(json.dumps(stats, indent=2), encoding='utf-8')
print(json.dumps(stats, indent=2))
