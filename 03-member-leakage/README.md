# Member-level leakage

**All data here is simulated.** No real claims, members or payer data are used. The numbers show how the method behaves under settings I chose, not how often this happens in real claims.

52,042 simulated claims from 4,000 members. Some members are riskier than others, and age, zip and tenure never change for a member, so together they act like an ID the model can memorize. AUC on held-out claims:

| Model | Random split by claim | Split by member |
|---|---|---|
| Logistic regression | 0.586 | 0.580 |
| Random forest | 0.712 | 0.522 |
| Boosted trees | 0.734 | 0.553 |

With a random split, 100% of test members also appear in training. Split by member (scikit-learn `GroupShuffleSplit`) and the flexible models fall to near coin-flip. If the model will score future claims, also test on a later time period.

## Run it

```
pip install -r ../requirements.txt
python 03_member_leakage.py
```

Fixed random seed, so you should get the numbers above (library versions can shift the last digit). Output from my run is in `results.txt`.

## Limits

- One simulation, one train/test split. The gaps depend on the settings chosen, so treat the numbers as an illustration.

Part of [claims-ml-simulations](../README.md).
