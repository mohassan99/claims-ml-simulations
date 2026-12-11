# SQL: days from received to paid, and the missing PARTITION BY

**Made-up rows.** No real claims, members or payer data are used.

`LAG(txn_date) OVER (ORDER BY txn_date)` returns the previous row in the whole table, which is usually a different claim. `LAG(txn_date) OVER (PARTITION BY claim_id ORDER BY txn_date)` returns the previous row for the same claim.

| Claim | Received | Paid | Days to pay (right) | "Days" without PARTITION BY |
|---|---|---|---|---|
| C1 | 2026-01-02 | 2026-01-20 | 18 | 5 |
| C3 | 2026-01-05 | 2026-02-01 | 27 | 12 |
| C5 | 2026-01-07 | 2026-01-15 | 8 | 8 |

Average days to pay: 17.7 with PARTITION BY, 8.3 without. The wrong version produces believable numbers, and one of the three is even correct by coincidence, which is why the bug survives.

## Run it

```
python 09_time_to_pay.py
```

Uses SQLite (3.25 or later for window functions), which ships with Python. Output from my run is in `results.txt`.

Part of [claims-ml-simulations](../README.md).
