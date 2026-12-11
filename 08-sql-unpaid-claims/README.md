# SQL: claims received but never paid

**Made-up rows.** No real claims, members or payer data are used.

Five claims are received and three are paid. The question: which claims were received but never paid? The answer is C2 and C4.

| Query | Result |
|---|---|
| `JOIN ... ON r.claim_id <> p.claim_id` | C1, C2, C3, C4, C5 (wrong) |
| `LEFT JOIN ... WHERE p.claim_id IS NULL` | C2, C4 |
| `NOT EXISTS (...)` | C2, C4 |
| `EXCEPT` | C2, C4 |

The `<>` join pairs each received claim with every other claim's payment (12 pairs from 5 received and 3 paid rows), so every claim comes back. "Not equal" is not the same as "no match."

Watch `NOT IN` too: after adding one paid row with a NULL claim_id, `NOT IN` returns nothing, while `NOT EXISTS` still returns C2 and C4.

## Run it

```
python 08_unpaid_claims.py
```

Uses SQLite, which ships with Python. Output from my run is in `results.txt`.

Part of [claims-ml-simulations](../README.md).
