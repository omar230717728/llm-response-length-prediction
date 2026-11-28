"""Shared evaluation helpers."""
from sklearn.metrics import classification_report, f1_score, mean_absolute_error, mean_squared_error, r2_score
import numpy as np
def classification_metrics(y_true, y_pred): return {"macro_f1": float(f1_score(y_true,y_pred,average="macro",zero_division=0)), "report": classification_report(y_true,y_pred,output_dict=True,zero_division=0)}
def regression_metrics(y_true, y_pred): return {"mae":float(mean_absolute_error(y_true,y_pred)),"rmse":float(np.sqrt(mean_squared_error(y_true,y_pred))),"r2":float(r2_score(y_true,y_pred))}
