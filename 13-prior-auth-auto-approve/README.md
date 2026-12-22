# Prior authorization: auto-approval thresholds by service type

**All data here is simulated.** No real claims, members or payer data are used. The numbers show how the method behaves under settings I chose, not how often this happens in real claims.

Simulated requests across imaging, outpatient surgery, home health and DME (durable medical equipment). A gradient boosting model predicts approval. Requests above a threshold are auto-approved; everything else goes to a clinical reviewer. The model never denies. Target: at most 2% of auto-approved requests would have been denied by a reviewer. Thresholds are chosen on a validation set and reported on 30,000 test requests.

| Service type | Would-deny rate, one threshold | Would-deny rate, per-type thresholds | Auto-approved, one / per-type |
|---|---|---|---|
| Imaging | 1.7% | 2.0% | 60% / 64% |
| Outpatient surgery | 1.7% | 1.4% | 39% / 36% |
| Home health | 2.5% | 2.3% | 32% / 28% |
| DME | 4.1% | 1.9% | 21% / 12% |
| All requests | 1.9% | 1.9% | 45% / 45% |

Thresholds picked on validation data carry some noise to the test set (home health lands at 2.3%). Recheck each service type on new data.

## Run it

```
pip install -r ../requirements.txt
python 13_prior_auth_auto_approve.py
```

Fixed random seed, so you should get the numbers above (library versions can shift the last digit). Output from my run is in `results.txt`.

Part of [claims-ml-simulations](../README.md).
