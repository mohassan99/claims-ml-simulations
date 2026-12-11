# pandas: a merge that duplicates claims

**Made-up rows.** No real claims, members or payer data are used.

Four claims, $825 paid. The provider file lists provider P2 twice (an address change kept as a second row). After `claims.merge(providers, on="provider_id", how="left")`:

- 6 rows instead of 4
- $1,475 paid instead of $825

Two arguments catch this:
- `validate="many_to_one"` raises `MergeError: Merge keys are not unique in right dataset` instead of quietly duplicating rows.
- `indicator=True` adds a `_merge` column showing claims whose provider isn't in the file (C4 here: `left_only`).

`drop_duplicates` fixes the row count, but it keeps whichever row comes first. In real work, decide which provider row is current on purpose.

## Run it

```
pip install -r ../requirements.txt
python 10_pandas_merge.py
```

Output from my run is in `results.txt`.

Part of [claims-ml-simulations](../README.md).
