# Calibration: same ranking, different probabilities

**All data here is simulated.** No real claims, members or payer data are used. The numbers show how the method behaves under settings I chose, not how often this happens in real claims.

100,000 simulated claims, 1.6% overpaid, three inputs. Two logistic regressions: one plain, one with `class_weight="balanced"`.

- AUC is the same: 0.841 for both.
- Average predicted chance of overpayment: plain 1.6%, weighted 31.7%. Actual rate: 1.6%.
- Among the top 2% of claims by score, the weighted model says 92.9%. Actual: 18.8%.
- Platt scaling (a logistic regression on the weighted model's score, fit on a validation set) fixes the probabilities. Brier score (average squared error of the predicted probabilities) goes from 0.158 to 0.015.

Review rule: flag a claim when chance of overpayment x recovery > review cost. With an assumed $50 review cost and $1,000 recovery, the cutoff is 5%:

| Scores used | Flagged | Caught | Net |
|---|---|---|---|
| Weighted, uncorrected | 35,224 | 638 | -$1,123,200 |
| Weighted, recalibrated | 2,636 | 284 | $152,200 |
| Plain, unweighted | 2,811 | 290 | $149,450 |

The review cost and recovery are assumptions. Replace them with your own.

## Run it

```
pip install -r ../requirements.txt
python 02_calibration.py
```

Fixed random seed, so you should get the numbers above (library versions can shift the last digit). Output from my run is in `results.txt`.

## Limits

- One simulation, one train/test split. The gaps depend on the settings chosen, so treat the numbers as an illustration.

- Assumed dollar values are not from any real program.

Part of [claims-ml-simulations](../README.md).
