"""Post 8: "claims received but never paid" in SQL. Three correct ways, and one join that looks right and isn't.
Runs on SQLite (built into Python). Made-up rows, no real data."""
import sqlite3

con = sqlite3.connect(":memory:")
con.executescript("""
CREATE TABLE claim_txn (claim_id TEXT, status TEXT, txn_date TEXT);
INSERT INTO claim_txn VALUES
 ('C1','received','2026-01-02'), ('C1','paid','2026-01-20'),
 ('C2','received','2026-01-03'),
 ('C3','received','2026-01-05'), ('C3','paid','2026-02-01'),
 ('C4','received','2026-01-06'),
 ('C5','received','2026-01-07'), ('C5','paid','2026-01-15');
""")

queries = {
"Wrong: join on <>": """
SELECT DISTINCT r.claim_id
FROM claim_txn r
JOIN claim_txn p ON r.claim_id <> p.claim_id AND p.status = 'paid'
WHERE r.status = 'received'
ORDER BY 1""",
"LEFT JOIN ... IS NULL": """
SELECT r.claim_id
FROM claim_txn r
LEFT JOIN claim_txn p ON p.claim_id = r.claim_id AND p.status = 'paid'
WHERE r.status = 'received' AND p.claim_id IS NULL
ORDER BY 1""",
"NOT EXISTS": """
SELECT r.claim_id
FROM claim_txn r
WHERE r.status = 'received'
  AND NOT EXISTS (SELECT 1 FROM claim_txn p WHERE p.claim_id = r.claim_id AND p.status = 'paid')
ORDER BY 1""",
"EXCEPT": """
SELECT claim_id FROM claim_txn WHERE status = 'received'
EXCEPT
SELECT claim_id FROM claim_txn WHERE status = 'paid'
ORDER BY 1""",
}
for name, q in queries.items():
    rows = [r[0] for r in con.execute(q)]
    print(f"{name:<24}{rows}")

pairs = con.execute("""
SELECT COUNT(*) FROM claim_txn r JOIN claim_txn p ON r.claim_id <> p.claim_id AND p.status = 'paid'
WHERE r.status = 'received'""").fetchone()[0]
print(f"\nThe <> join builds {pairs} received-paid pairs from 5 received rows and 3 paid rows.")
print("Every received claim pairs with some other claim's payment, so every claim comes back.")

# The trap with NOT IN: a NULL in the subquery makes it return nothing.
con.execute("INSERT INTO claim_txn VALUES (NULL, 'paid', '2026-02-03')")
not_in = [r[0] for r in con.execute("""
SELECT claim_id FROM claim_txn WHERE status = 'received'
AND claim_id NOT IN (SELECT claim_id FROM claim_txn WHERE status = 'paid') ORDER BY 1""")]
not_exists = [r[0] for r in con.execute(queries["NOT EXISTS"])]
print(f"\nAfter one paid row with a NULL claim_id:  NOT IN -> {not_in}   NOT EXISTS -> {not_exists}")
