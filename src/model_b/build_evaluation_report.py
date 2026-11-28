"""Build reproducible Model B validation/test tables and publication charts."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[2]
SAVED = ROOT/'model_b_checkpoint/resumed_20261125'
OUT = ROOT/'reports/model_b_evaluation'
OUT.mkdir(parents=True, exist_ok=True)
with np.load(SAVED/'model_b_history/validation_predictions.npz') as a, np.load(
        SAVED/'model_b_neural_history/validation_predictions.npz') as b:
    assert np.array_equal(a['sample_ids'], b['sample_ids'])
    assert np.array_equal(a['labels'], b['labels'])
    y = a['labels'].astype(int)
    probability = .5*a['probabilities']+.5*b['probabilities']
pred = probability[:,:2].argmax(1)
pred[probability[:,2]>=.35] = 2
vp,vr,vf,vs = precision_recall_fscore_support(y,pred,labels=[0,1,2],zero_division=0)
validation = {'rows':len(y),'accuracy':float(accuracy_score(y,pred)),
    'macro_f1':float(vf.mean()),'precision':vp.tolist(),'recall':vr.tolist(),
    'class_f1':vf.tolist(),'class_support':vs.tolist(),
    'confusion_matrix':confusion_matrix(y,pred,labels=[0,1,2]).tolist()}
# Fixed-rule test values reported from Kaggle CELL B12 on 2026-11-25.
test = {'rows':213156,'accuracy':0.827150068494436,'macro_f1':0.651052717863978,
    'class_f1':[0.8843437080168397,0.6750522623392269,0.3937621832358674],
    'precision':[0.8694322731141443,0.7066503467972256,0.4894991922455573],
    'recall':[0.8997755536126734,0.6461590639308122,0.3293478260869565],
    'class_support':[153266,58970,920]}
report={'model':'Fixed 50/50 history LightGBM + neural ensemble; long probability >=0.35',
        'validation':validation,'test':test,
        'test_provenance':'CELL B12 user-reported output; test probabilities not stored locally',
        'selection_note':'Weights and threshold chosen on validation before test was opened.'}
(OUT/'metrics.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
with (OUT/'metrics.csv').open('w',newline='',encoding='utf-8') as f:
    writer=csv.writer(f)
    writer.writerow(['split','class','support','precision','recall','f1','accuracy','macro_f1'])
    for name,data in [('validation',validation),('test',test)]:
        for i,label in enumerate(['short','medium','long']):
            writer.writerow([name,label,data['class_support'][i],data['precision'][i],
                data['recall'][i],data['class_f1'][i],data['accuracy'],data['macro_f1']])

plt.rcParams.update({'font.size':11,'figure.dpi':150})
fig,ax=plt.subplots(figsize=(8,4.8))
classes=['Short','Medium','Long']; x=np.arange(3); width=.34
for offset,name,data,color in [(-width/2,'Validation',validation,'#377eb8'),
                               (width/2,'Test',test,'#e68632')]:
    bars=ax.bar(x+offset,np.array(data['class_f1'])*100,width,label=name,color=color)
    ax.bar_label(bars,fmt='%.1f',padding=2,fontsize=9)
ax.set_xticks(x,classes);ax.set_ylim(0,100);ax.set_ylabel('F1 score (%)')
ax.set_title('Model B: F1 by response-length class');ax.legend();ax.grid(axis='y',alpha=.2)
fig.tight_layout();fig.savefig(OUT/'class_f1_validation_vs_test.png');plt.close(fig)

fig,ax=plt.subplots(figsize=(7,4.5));x=np.arange(2)
for offset,name,data,color in [(-.18,'Validation',validation,'#377eb8'),(.18,'Test',test,'#e68632')]:
    bars=ax.bar(x+offset,[data['accuracy']*100,data['macro_f1']*100],.36,label=name,color=color)
    ax.bar_label(bars,fmt='%.1f',padding=2)
ax.set_xticks(x,['Accuracy','Macro F1']);ax.set_ylim(0,100);ax.set_ylabel('Score (%)')
ax.set_title('Model B: overall evaluation');ax.legend();ax.grid(axis='y',alpha=.2)
fig.tight_layout();fig.savefig(OUT/'overall_validation_vs_test.png');plt.close(fig)

matrix=np.array(validation['confusion_matrix'])
fig,ax=plt.subplots(figsize=(6,5));im=ax.imshow(matrix,cmap='Blues')
for i in range(3):
    for j in range(3):
        ax.text(j,i,f'{matrix[i,j]:,}',ha='center',va='center',
                color='white' if matrix[i,j]>matrix.max()/2 else 'black')
ax.set_xticks(range(3),classes);ax.set_yticks(range(3),classes)
ax.set_xlabel('Predicted');ax.set_ylabel('Actual');ax.set_title('Validation confusion matrix')
fig.colorbar(im,ax=ax,label='Examples');fig.tight_layout()
fig.savefig(OUT/'validation_confusion_matrix.png');plt.close(fig)
print('EVALUATION_REPORT_COMPLETE',json.dumps({'validation':validation,'test':test}),flush=True)
