# Precision at review capacity beats ROC AUC for rare outcomes

**All data here is simulated.** No real claims, members or payer data are used. The numbers show how the method behaves under settings I chose, not how often this happens in real claims.

200,000 simulated claims, 0.55% overpaid. Model A sees mild signals spread across all claims. Model B sees those signals less clearly but also sees a sharp pattern present in 0.4% of claims. Both are logistic regressions. Results on 100,000 held-out claims:

| | Model A | Model B |
|---|---|---|
| ROC AUC | 0.790 | 0.781 |
| PR AUC (average precision) | 0.030 | 0.106 |
| Overpaid found in top 1% (1,000 claims) | 57 | 107 |
| Precision in top 1% | 5.7% | 10.7% |
| Overpaid found in top 5% (5,000 claims) | 171 | 191 |

ROC AUC (area under the ROC curve) rewards ranking across all claims, and almost all claims are clean, so it barely notices what happens at the top of the list. PR AUC and precision at your review capacity measure the part of the list reviewers actually work. Random picking gives 0.55% precision.

## Run it

```
pip install -r ../requirements.txt
python 04_precision_recall.py
```

Fixed random seed, so you should get the numbers above (library versions can shift the last digit). Output from my run is in `results.txt`.

## Limits

- One simulation. The gaps depend on the settings chosen, so treat the numbers as an illustration.

Part of [claims-ml-simulations](../README.md).
