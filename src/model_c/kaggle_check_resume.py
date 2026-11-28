# CELL C05R — CHECK MODEL C RESUME FILES. Run before restarting C05.
from pathlib import Path
import json

working=Path('/kaggle/working/model_c_finetune')
files=[]
for root in [working,Path('/kaggle/input')]:
    candidates=[working/'last.pt'] if root==working else list(root.rglob('model_c_finetune/last.pt'))
    for path in candidates:
        if path.is_file():
            files.append({'path':str(path),'size_mb':round(path.stat().st_size/1e6,1)})
print('C05R_CHECKPOINTS',json.dumps(files),flush=True)
if working.is_dir():
    print('C05R_WORKING_FILES',[(p.name,round(p.stat().st_size/1e6,1))
                               for p in sorted(working.iterdir()) if p.is_file()],flush=True)
else:
    print('C05R_WORKING_FOLDER_MISSING',flush=True)
print('C05R_DECISION','RESUME_C05' if files else 'NO_SAVED_CHECKPOINT_FOUND',flush=True)
