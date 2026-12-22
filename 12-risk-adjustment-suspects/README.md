# Risk adjustment: suspecting models and coded labels

**All data here is simulated.** No real claims, members or payer data are used. The numbers show how the method behaves under settings I chose, not how often this happens in real claims.

100,000 simulated members, 6.6% diabetic. A diagnosis is coded mostly when the member has office visits, so 1.9% of members are diabetic but uncoded. Pharmacy (metformin) and lab (high A1c) signals are available. Each approach sends 1,000 test-half charts to review.

| Approach | Already coded | New condition found | Not diabetic |
|---|---|---|---|
| A. Trained on coded diagnoses, all members | 822 | 111 | 67 |
| B. Same model, uncoded members only | 0 | 408 | 592 |
| C. Trained on 2,000 chart reviews (true condition), uncoded only | 0 | 478 | 522 |

Coded diagnoses are positive-unlabeled data: the model trained on them learns that visits predict a code. A suspect list is a reason to review a chart, never a reason to submit a diagnosis.

## Run it

```
pip install -r ../requirements.txt
python 12_risk_adjustment_suspects.py
```

Fixed random seed, so you should get the numbers above (library versions can shift the last digit). Output from my run is in `results.txt`.

Part of [claims-ml-simulations](../README.md).
