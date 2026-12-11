# SHAP: reasons for one flagged claim, and where they mislead

**All data here is simulated.** No real claims, members or payer data are used. The numbers show how the method behaves under settings I chose, not how often this happens in real claims.

40,000 simulated claims, 1.3% overpaid. In the true rule, risk rises with units billed, with modifier 25 on a visit within 7 days of the last one, and with the provider's past overpayment rate. Billed amount and weekend have no effect, but billed amount is driven by units (r = 0.84). A gradient boosting model (test AUC 0.797) is explained with SHAP (SHapley Additive exPlanations) via `shap.TreeExplainer`.

One flagged claim (10th-highest score, actually overpaid), score 41.6% against an average of 0.7%. Contributions are in log-odds and add up to the score:

| Input | Value | Contribution |
|---|---|---|
| Units | 12 | +2.89 |
| Provider's past overpayment rate | 15.1% | +1.22 |
| Billed amount | $668 | +0.53 |
| Days since last visit | 26.6 | -0.08 |
| Weekend | 0 | +0.06 |
| Modifier 25 | 0 | -0.01 |

Base -4.94 + contributions +4.60 = -0.34 log-odds = 41.6%.

Billed amount has no effect in the simulation, yet it gets +0.53 here and an average absolute contribution of 0.132 across claims, because it rides along with units. SHAP explains what the model uses, not what causes overpayment.

## Run it

```
pip install -r ../requirements.txt
python 05_shap_explanations.py
```

Fixed random seed, so you should get the numbers above (library versions can shift the last digit). Output from my run is in `results.txt`.

## Limits

- One simulation. The gaps depend on the settings chosen, so treat the numbers as an illustration.

Part of [claims-ml-simulations](../README.md).
