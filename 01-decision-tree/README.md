# Decision tree: IF/THEN rules from data

**All data here is simulated.** No real claims, members or payer data are used. The numbers show how the method behaves under settings I chose, not how often this happens in real claims.

60,000 simulated claims, about 3% overpaid. The overpayment risk jumps when a same-day repeat claim is also billed well above average, and out-of-network claims add risk. A depth-3 tree (minimum 200 claims per leaf) recovers that structure as readable rules.

On 24,000 held-out claims:

| Rule | Claims | Overpaid | Share of all overpaid |
|---|---|---|---|
| Repeat same day + billed above 0.5 SD + out of network | 138 | 54.3% | 10.7% |
| Repeat same day + billed above 0.5 SD + in network | 563 | 35.2% | 28.3% |
| Everything else | 23,299 | 1.8% | 61.0% |

The top two rules cover 2.9% of claims and 39.0% of overpaid claims.

Depth matters. AUC (area under the ROC curve: 0.5 is a coin flip, 1.0 is a perfect ranking):

| Model | Train AUC | Test AUC |
|---|---|---|
| Logistic regression | | 0.764 |
| Tree, depth 3 | 0.767 | 0.758 |
| Tree, no depth limit | 1.000 | 0.575 |

Trees are unstable on small samples. Across 50 random samples of 3,000 training claims, test AUC ranged from 0.655 to 0.757, and the first split changed in 8 of 50 fits (those refits used a minimum of 50 claims per leaf).

## Run it

```
pip install -r ../requirements.txt
python 01_decision_tree.py
```

Fixed random seed, so you should get the numbers above (library versions can shift the last digit). Output from my run is in `results.txt`.

## Limits

- One simulation, one train/test split. The gaps depend on the settings chosen, so treat the numbers as an illustration.

Part of [claims-ml-simulations](../README.md).
