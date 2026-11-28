# CELL C04 — INSPECT ARENA CSV FORMAT. Run only this cell; no training.
import ast
import json
from pathlib import Path
import pandas as pd

path=Path('/kaggle/input/datasets/arpit1bansal/lmsyschatbot-arena-conversations/train2.csv')
assert path.is_file(),path
frame=pd.read_csv(path,nrows=5)
print('C04_COLUMNS',frame.columns.tolist())
for i,row in frame.head(3).iterrows():
    value=row['conversation_a']
    print('C04_RAW',i,'model',row.get('model_a'),'language',row.get('language'),
          'type',type(value).__name__,'excerpt',repr(value)[:700])
    for name,parse in [('json',json.loads),('python_literal',ast.literal_eval)]:
        try:
            parsed=parse(value)
            preview=parsed[:2] if isinstance(parsed,list) else parsed
            print('C04_PARSED',i,name,'type',type(parsed).__name__,
                  'preview',repr(preview)[:700])
        except Exception as exc:
            print('C04_PARSE_FAILED',i,name,type(exc).__name__,str(exc)[:150])
