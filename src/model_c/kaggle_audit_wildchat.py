# CELL C01 — WILDCHAT DATA AUDIT. No training or dataset changes.
"""Inspect external response lengths and model compatibility on a bounded sample."""
import json
from collections import Counter, defaultdict
from pathlib import Path
import pandas as pd
import tiktoken
from datasets import load_dataset

SOURCE = 'allenai/WildChat-1M'
LIMIT = 100000  # First audit; do not claim full-dataset counts.
DATA = Path('/kaggle/input/datasets/omarbinh/dataset-and-chunks/examples.parquet')
OUT = Path('/kaggle/working/model_c_wildchat_audit')
OUT.mkdir(exist_ok=True)

known = set(pd.read_parquet(DATA, columns=['model_id']).model_id.dropna().str.lower().unique())
tok = tiktoken.get_encoding('cl100k_base')
counts = Counter()
long_counts = Counter()
turns = Counter()
examples = defaultdict(list)
stream = load_dataset(SOURCE, split='train', streaming=True).shuffle(seed=42, buffer_size=10000)

for number, row in enumerate(stream, 1):
    model = str(row.get('model') or '').lower()
    counts[model] += 1
    messages = row.get('conversation') or []
    for i, message in enumerate(messages):
        if message.get('role') != 'assistant' or i == 0:
            continue
        previous = messages[i-1]
        if previous.get('role') != 'user':
            continue
        prompt = previous.get('content') or ''
        response = message.get('content') or ''
        if not prompt or not response:
            continue
        length = len(tok.encode_ordinary(response))
        turns[model] += 1
        if length >= 769:
            long_counts[model] += 1
            if len(examples[model]) < 3:
                examples[model].append({'prompt_excerpt':prompt[:180],
                                        'response_tokens':length})
    if number % 20000 == 0:
        print('C01_SCANNED',number,'conversations',flush=True)
    if number >= LIMIT:
        break

model_table=[]
for model in sorted(counts):
    family = ('gpt-4' if model.startswith('gpt-4-') else
              'gpt-3.5-turbo' if model.startswith('gpt-3.5-') else model)
    model_table.append({'wildchat_model':model,'lmsys_exact_match':model in known,
        'lmsys_family_match_only':family in known and model not in known,
        'conversations_scanned':counts[model], 'assistant_turns_scanned':turns[model],
        'long_turns_scanned':long_counts[model], 'example_long_prompts':examples[model]})
result={'source':SOURCE,'conversations_scanned':sum(counts.values()),
        'scan_limit':LIMIT,'lmsys_model_ids':sorted(known),
        'model_table':model_table,
        'decision_rule':'Exact model IDs can be candidates. Family-only matches require separate validation because version and generation settings may differ.',
        'note':'This is a shuffled, bounded initial audit, not a full WildChat count. No examples have been added to training.'}
(OUT/'audit.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print('C01_WILDCHAT_AUDIT_COMPLETE',json.dumps(result),flush=True)
