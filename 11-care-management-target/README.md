# Care management: predict what a care manager can change

**All data here is simulated.** No real claims, members or payer data are used. The numbers show how the method behaves under settings I chose, not how often this happens in real claims.

100,000 simulated members. Avoidable admissions rise with chronic conditions and poor medication adherence (proportion of days covered under 80%). Dialysis and cancer treatment add large costs that outreach can't avoid. Two gradient boosting models use the same inputs: one predicts next-year cost, the other predicts next-year avoidable admissions (Poisson loss). Each picks the top 2% of 50,000 test members (1,000) for outreach.

| List | Avoidable admissions on list | Share of all | On dialysis or in cancer treatment | Avg chronic conditions |
|---|---|---|---|---|
| Predict next-year cost | 333 | 4% | 97% | 1.55 |
| Predict avoidable admissions | 1,234 | 16% | 3% | 3.77 |
| Random 2% | 171 | 2% | 3% | 0.95 |

Related real-world finding: Obermeyer et al. (2019), *Dissecting racial bias in an algorithm used to manage the health of populations*, Science 366(6464):447-453, https://doi.org/10.1126/science.aax2342.

## Run it

```
pip install -r ../requirements.txt
python 11_care_management_target.py
```

Fixed random seed, so you should get the numbers above (library versions can shift the last digit). Output from my run is in `results.txt`.

Part of [claims-ml-simulations](../README.md).
