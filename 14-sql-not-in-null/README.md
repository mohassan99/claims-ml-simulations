# SQL: NOT IN vs NOT EXISTS with NULLs

**Made-up rows.** No real claims, members or payer data are used.

Received claims: C1, C2, C3, C4 and one row with a NULL claim_id. Paid: C1, C3.

| | NOT IN | NOT EXISTS |
|---|---|---|
| No NULL in paid | C2, C4 | NULL row, C2, C4 |
| One NULL added to paid | (no rows) | NULL row, C2, C4 |

`'C2' NOT IN ('C1','C3',NULL)` expands to `C2<>C1 AND C2<>C3 AND C2<>NULL`. The last test is UNKNOWN, so the whole test is UNKNOWN and WHERE drops the row. Filtering the subquery with `WHERE claim_id IS NOT NULL` restores C2 and C4.

## Run it

```
python 14_not_in_null.py
```

Uses SQLite, which ships with Python. Output from my run is in `results.txt`.

Part of [claims-ml-simulations](../README.md).
