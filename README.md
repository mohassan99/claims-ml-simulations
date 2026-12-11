# Claims ML simulations

Small, runnable simulations and code examples behind my LinkedIn posts on machine learning (ML), SQL and Python for healthcare claims and payment integrity. Each folder has its own README, code and results.

**All data here is simulated or made up.** No real claims, members or payer data are used. The numbers show how the method behaves under settings I chose, not how often this happens in real claims.

| Folder | Topic |
|---|---|
| [01-decision-tree](01-decision-tree/) | A decision tree writes readable IF/THEN rules, and why depth limits matter |
| [02-calibration](02-calibration/) | Two models with the same AUC, very different probabilities and dollar outcomes |
| [03-member-leakage](03-member-leakage/) | Splitting test data by claim instead of by member inflates AUC |
| [04-precision-recall](04-precision-recall/) | With rare overpayments, ROC AUC can pick the wrong model; precision at review capacity doesn't |
| [05-shap-explanations](05-shap-explanations/) | SHAP gives reasons for one flagged claim, and correlated inputs split the credit |
| [06-drift](06-drift/) | A model trained once decays as billing changes; PSI warns before labels arrive |
| [07-new-schemes](07-new-schemes/) | A supervised model misses a scheme it never saw; an anomaly score finds some of it |
| [08-sql-unpaid-claims](08-sql-unpaid-claims/) | SQL: claims received but never paid, three right ways and a join that looks right |
| [09-sql-time-to-pay](09-sql-time-to-pay/) | SQL: days to pay with LAG, and what a missing PARTITION BY does |
| [10-pandas-merge](10-pandas-merge/) | pandas: a merge that duplicates claims, and validate/indicator to catch it |

## Run everything

```
pip install -r requirements.txt
cd 01-decision-tree && python 01_decision_tree.py && cd ..
cd 02-calibration && python 02_calibration.py && cd ..
cd 03-member-leakage && python 03_member_leakage.py && cd ..
cd 04-precision-recall && python 04_precision_recall.py && cd ..
cd 05-shap-explanations && python 05_shap_explanations.py && cd ..
cd 06-drift && python 06_drift.py && cd ..
cd 07-new-schemes && python 07_new_schemes.py && cd ..
cd 08-sql-unpaid-claims && python 08_unpaid_claims.py && cd ..
cd 09-sql-time-to-pay && python 09_time_to_pay.py && cd ..
cd 10-pandas-merge && python 10_pandas_merge.py && cd ..
```

Each script uses a fixed random seed. AUC = area under the ROC curve (0.5 is a coin flip, 1.0 is a perfect ranking).
