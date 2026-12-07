import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

# Пример: свои vs чужие (замени на реальные из validator_negative.py)
own_reject = np.array([0, 0, 1, 0, 0])
foreign_reject = np.array([1, 1, 1, 1, 0])
y_true = np.array([0]*len(own_reject) + [1]*len(foreign_reject))
y_score = np.concatenate([own_reject, foreign_reject])
auc = roc_auc_score(y_true, y_score)
df = pd.DataFrame([{"metric": "roc_auc", "value": auc},
                   {"metric": "own_reject_rate", "value": own_reject.mean()},
                   {"metric": "foreign_reject_rate", "value": foreign_reject.mean()}])
df.to_csv("lab4/validator_metrics.csv", index=False)
print(df)
