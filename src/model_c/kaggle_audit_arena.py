# CELL C03 — ARENA EXTERNAL DATA AUDIT. Run only this cell; no training changes.
"""Count eligible long responses and prompt overlap for paired Arena data."""
print('C03_VERSION 3_BALANCED_DICT_PARSER_AND_NONZERO_TURN_CHECK', flush=True)
import ast
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import tiktoken

SOURCE=Path('/kaggle/input/datasets/arpit1bansal/lmsyschatbot-arena-conversations')
BASE=Path('/kaggle/input/datasets/omarbinh/dataset-and-chunks/examples.parquet')
OUT=Path('/kaggle/working/model_c_arena_audit')
OUT.mkdir(exist_ok=True)
assert SOURCE.is_dir(),f'Missing Arena Input: {SOURCE}'
parquet_files=sorted(SOURCE.rglob('*.parquet'))
csv_files=sorted(SOURCE.rglob('*.csv'))
assert parquet_files or csv_files, (
    f'No Parquet or CSV files found under {SOURCE}; entries: {[p.name for p in SOURCE.iterdir()]}')
arena=pd.concat([*[pd.read_parquet(p) for p in parquet_files],
                 *[pd.read_csv(p,low_memory=False) for p in csv_files]],ignore_index=True)
print('C03_SCHEMA',arena.columns.tolist(),'ROWS',len(arena),flush=True)
paired={'model_a','model_b','conversation_a','conversation_b'}
competition={'model_a','model_b','prompt','response_a','response_b'}
if paired.issubset(arena.columns):
    schema_kind='paired_conversations'
elif competition.issubset(arena.columns):
    schema_kind='competition_prompt_response_arrays'
else:
    raise AssertionError('This mirror lacks prompt/response pairs needed for token lengths. '
                         f'Send C03_SCHEMA; columns are {arena.columns.tolist()}')
print('C03_SCHEMA_KIND',schema_kind,flush=True)

def digest(model,prompt):
    normalized=' '.join(prompt.casefold().split())
    return hashlib.blake2b((model+'\0'+normalized).encode('utf-8'),digest_size=16).digest()

# Exact prompt+model overlap is checked against train, validation, and test.
seen_by_split=defaultdict(set)
known_models=set()
for batch in pq.ParquetFile(BASE).iter_batches(batch_size=25000,
        columns=['model_id','current_prompt','split']):
    block=batch.to_pydict()
    for model,prompt,split in zip(block['model_id'],block['current_prompt'],block['split']):
        model=str(model).lower()
        known_models.add(model)
        if isinstance(prompt,str) and prompt:
            seen_by_split[split].add(digest(model,prompt))
print('C03_BASE_INDEX_READY',
      {k:len(v) for k,v in seen_by_split.items()},flush=True)

tok=tiktoken.get_encoding('cl100k_base')
counts=Counter()
examples=defaultdict(list)
unique_external=set()
def messages(value):
    if isinstance(value,str):
        try: value=json.loads(value)
        except json.JSONDecodeError:
            try: value=ast.literal_eval(value)
            except (ValueError,SyntaxError):
                # This CSV serializes a NumPy object array as "[{'content': ...}\n {'content': ...}]"
                # with no comma between dictionaries. Find balanced dictionary literals,
                # respecting quotes and escapes inside response text.
                objects=[]
                depth=0
                start=None
                quote=None
                escaped=False
                for pos,char in enumerate(value):
                    if quote:
                        if escaped: escaped=False
                        elif char=='\\': escaped=True
                        elif char==quote: quote=None
                    elif char in ("'",'"'):
                        quote=char
                    elif char=='{':
                        if depth==0: start=pos
                        depth+=1
                    elif char=='}' and depth:
                        depth-=1
                        if depth==0 and start is not None:
                            try: objects.append(ast.literal_eval(value[start:pos+1]))
                            except (ValueError,SyntaxError): return []
                            start=None
                value=objects if depth==0 and quote is None else []
    if isinstance(value,(list,np.ndarray)):
        return [v for v in value if isinstance(v,dict)]
    return []

def array(value):
    if isinstance(value,str):
        try: value=json.loads(value)
        except json.JSONDecodeError:
            try: value=ast.literal_eval(value)
            except (ValueError,SyntaxError): return []
    if isinstance(value,(list,np.ndarray)):
        return [item.get('content','') if isinstance(item,dict) else item
                for item in value]
    return []

for _,row in arena.iterrows():
    language=str(row.get('language') or '').lower() if 'language' in arena.columns else 'unknown'
    if language not in {'en','english','en-us','en-gb','unknown'}:
        counts['excluded_non_english']+=1
        continue
    if language=='unknown': counts['language_unknown_rows']+=1
    for side in ('a','b'):
        model=str(row[f'model_{side}'] or '').lower()
        if model not in known_models:
            counts['excluded_model_name_mismatch']+=1
            continue
        counts[f'{model}:paired_conversations']+=1
        if schema_kind=='paired_conversations':
            thread=messages(row[f'conversation_{side}'])
            if not thread: counts['conversation_parse_failed']+=1
            pairs=[]
            for i in range(1,len(thread)):
                previous,current=thread[i-1],thread[i]
                if previous.get('role')=='user' and current.get('role')=='assistant':
                    pairs.append((previous.get('content'),current.get('content')))
        else:
            pairs=list(zip(array(row['prompt']),array(row[f'response_{side}'])))
        for prompt,response in pairs:
            if not isinstance(prompt,str) or not isinstance(response,str) or not prompt or not response:
                continue
            counts[f'{model}:all_valid_turns']+=1
            length=len(tok.encode_ordinary(response))
            if length<769:
                continue
            counts[f'{model}:long_turns']+=1
            key=digest(model,prompt)
            overlaps=[split for split,keys in seen_by_split.items() if key in keys]
            if overlaps:
                for split in overlaps: counts[f'{model}:long_overlap_{split}']+=1
                continue
            if key in unique_external:
                counts[f'{model}:long_duplicate_within_arena']+=1
                continue
            unique_external.add(key)
            counts[f'{model}:long_unique_nonoverlap']+=1
            if len(examples[model])<4:
                examples[model].append({'prompt_excerpt':prompt[:180],
                                        'response_tokens':length})

result={'source':str(SOURCE),'schema_kind':schema_kind,'arena_rows':len(arena),
        'known_model_ids':sorted(known_models),
        'counts':dict(sorted(counts.items())),'unique_external_long_prompts':len(unique_external),
        'example_candidates':dict(examples),
        'overlap_rule':'casefolded whitespace-normalized current prompt plus exact model name; conservative prompt-level screen',
        'decision_note':'No external rows have been added. Candidate responses still require manual quality and source-overlap review before training.'}
assert sum(value for key,value in counts.items() if key.endswith(':all_valid_turns'))>0, (
    'Conversation parsing still found zero turns. Do not interpret candidate count as zero.')
(OUT/'audit.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print('C03_ARENA_AUDIT_COMPLETE',json.dumps(result),flush=True)
