import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, recall_score

def regression(y, pred):
    err = np.abs(np.asarray(y) - np.asarray(pred))
    return {"mae": float(err.mean()), "rmse": float(np.sqrt((err**2).mean())),
            "median_ae": float(np.median(err))}

def classification(y, p):
    hard = p >= 0.5
    return {"pr_auc": float(average_precision_score(y, p)), "brier": float(brier_score_loss(y, p)),
            "recall": float(recall_score(y, hard)), "f1": float(f1_score(y, hard))}
