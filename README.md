# Claims ML simulations

Small, runnable simulations behind my LinkedIn posts on machine learning (ML) for healthcare claims and payment integrity. Each folder has its own README, code and results.

**All data here is simulated.** No real claims, members or payer data are used. The numbers show how the method behaves under settings I chose, not how often this happens in real claims.

| Folder | Topic |
|---|---|
| [01-decision-tree](01-decision-tree/) | A decision tree writes readable IF/THEN rules, and why depth limits matter |
| [02-calibration](02-calibration/) | Two models with the same AUC, very different probabilities and dollar outcomes |
| [03-member-leakage](03-member-leakage/) | Splitting test data by claim instead of by member inflates AUC |

## Run everything

```
pip install -r requirements.txt
cd 01-decision-tree && python 01_decision_tree.py && cd ..
cd 02-calibration && python 02_calibration.py && cd ..
cd 03-member-leakage && python 03_member_leakage.py && cd ..
```

Each script uses a fixed random seed. AUC = area under the ROC curve (0.5 is a coin flip, 1.0 is a perfect ranking).
