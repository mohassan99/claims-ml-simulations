# Random forest vs XGBoost: what an extra tree learns

**All data here is simulated.** No real claims, members or payer data are used. The numbers show how the method behaves under settings I chose, not how often this happens in real claims.

40,000 simulated claims (10,000 to train, 30,000 to test), about 26% denied. Both models are trained with 100 to 2,000 trees, once on correct labels and once with 10% of the training labels flipped. Test labels are always correct. Values are AUC.

| Trees | Random forest | XGBoost | Random forest, 10% wrong labels | XGBoost, 10% wrong labels |
|---|---|---|---|---|
| 100 | 0.726 | 0.743 | 0.711 | 0.734 |
| 300 | 0.730 | 0.730 | 0.718 | 0.711 |
| 1,000 | 0.732 | 0.705 | 0.720 | 0.673 |
| 2,000 | 0.732 | 0.692 | 0.721 | 0.655 |

XGBoost uses learning_rate=0.1 and max_depth=4 with no early stopping, on purpose. With early stopping on 2,000 held-out training claims it stopped at 42 trees (AUC 0.745) with correct labels and 47 trees (AUC 0.737) with wrong ones.

## Run it

```
pip install -r ../requirements.txt
python 15_random_forest_vs_boosting.py
```

Fixed random seed, so you should get the numbers above (library versions can shift the last digit). Output from my run is in `results.txt`.

Part of [claims-ml-simulations](../README.md).
