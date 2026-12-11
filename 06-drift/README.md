# Drift: a model decays when billing behavior changes

**All data here is simulated.** No real claims, members or payer data are used. The numbers show how the method behaves under settings I chose, not how often this happens in real claims.

30,000 simulated claims per quarter. Through 2025Q3, overpayment risk comes from high units and out-of-network claims. From 2025Q4 a new pattern appears: high-billed telehealth claims, while telehealth's share of claims grows every quarter. A gradient boosting model is trained once on 2025Q1-Q2 and never retrained.

| Period | Overpaid | AUC | Overpaid caught in top 2% | Telehealth share | PSI, telehealth |
|---|---|---|---|---|---|
| 2025Q1-Q2 holdout | 1.7% | 0.854 | 27% | 14% | 0.000 |
| 2025Q3 | 1.5% | 0.852 | 27% | 26% | 0.090 |
| 2025Q4 | 2.6% | 0.780 | 21% | 34% | 0.223 |
| 2026Q1 | 3.1% | 0.768 | 18% | 42% | 0.401 |
| 2026Q2 | 3.6% | 0.759 | 17% | 50% | 0.636 |

Retraining on 2025Q4-2026Q1 claims lifts 2026Q2 to AUC 0.916, with 31% of overpaid claims caught in the top 2%.

PSI (population stability index) compares an input's distribution with the training data and needs no labels, so it can warn before audit results arrive. Common rule of thumb: under 0.10 stable, 0.10-0.25 watch, over 0.25 investigate.

## Run it

```
pip install -r ../requirements.txt
python 06_drift.py
```

Fixed random seed, so you should get the numbers above (library versions can shift the last digit). Output from my run is in `results.txt`.

## Limits

- One simulation. The gaps depend on the settings chosen, so treat the numbers as an illustration.
- Real audit labels arrive months late, so AUC by quarter is only known in hindsight.

Part of [claims-ml-simulations](../README.md).
