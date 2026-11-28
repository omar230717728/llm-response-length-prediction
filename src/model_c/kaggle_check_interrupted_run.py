# CELL C05A — CHECK INTERRUPTED MODEL C RUN. Safe read-only cell.
from pathlib import Path
import torch

root=Path('/kaggle/working/model_c_finetune')
print('C05A_OUTPUT_EXISTS',root.exists())
if root.exists():
    print('C05A_FILES',[(p.name,round(p.stat().st_size/1e6,1))
                       for p in sorted(root.iterdir()) if p.is_file()])
    checkpoint=root/'last.pt'
    if checkpoint.exists():
        saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
        print('C05A_RESUME',{'epoch':saved['epoch'],
                             'next_row':saved['next_offset'],
                             'completed_training_rows':(saved['epoch']-1)*1059139+saved['next_offset']})
    else:
        print('C05A_RESUME',None)
