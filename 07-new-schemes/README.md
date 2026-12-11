# New schemes: what a supervised model can't see

**All data here is simulated.** No real claims, members or payer data are used. The numbers show how the method behaves under settings I chose, not how often this happens in real claims.

100,000 simulated claims. A known scheme (1.2% of claims: high units, out of network) is labeled by past audits. A new scheme (0.4%: many visits in 30 days, members far from the provider, normal units) has never been audited, so it has no labels. On 40,000 held-out claims, with review capacity of the top 2% (800 claims):

| Method | Known scheme found | New scheme found |
|---|---|---|
| Supervised model (audit labels) | 390 of 511 (76%) | 0 of 166 (0%) |
| Isolation forest (no labels) | 222 of 511 (43%) | 76 of 166 (46%) |
| 1.5% supervised + 0.5% anomaly | 369 of 511 (72%) | 54 of 166 (33%) |

Of the 200 claims the anomaly score added, 30% belonged to either scheme. The rest were just unusual, which is the cost of looking for what you don't know yet.

## Run it

```
pip install -r ../requirements.txt
python 07_new_schemes.py
```

Fixed random seed, so you should get the numbers above (library versions can shift the last digit). Output from my run is in `results.txt`.

## Limits

- One simulation. The gaps depend on the settings chosen, so treat the numbers as an illustration.

Part of [claims-ml-simulations](../README.md).
