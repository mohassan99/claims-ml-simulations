"""Post 9: days from received to paid with a window function. Leave out PARTITION BY and the numbers still look plausible.
Runs on SQLite (built into Python, version 3.25 or later for window functions). Made-up rows, no real data."""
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

def show(title, q):
    print(f"\n{title}")
    for r in con.execute(q):
        print("  ", r)

wrong = """
SELECT claim_id, status, txn_date,
       julianday(txn_date) - julianday(LAG(txn_date) OVER (ORDER BY txn_date)) AS days_since_prev
FROM claim_txn
WHERE status IN ('received','paid')
ORDER BY txn_date"""
show("Wrong: LAG without PARTITION BY (previous row of ANY claim)", wrong)

right = """
WITH ordered AS (
  SELECT claim_id, status, txn_date,
         LAG(txn_date) OVER (PARTITION BY claim_id ORDER BY txn_date) AS prev_date,
         LAG(status)   OVER (PARTITION BY claim_id ORDER BY txn_date) AS prev_status
  FROM claim_txn
)
SELECT claim_id, prev_date AS received, txn_date AS paid,
       CAST(julianday(txn_date) - julianday(prev_date) AS INTEGER) AS days_to_pay
FROM ordered
WHERE status = 'paid' AND prev_status = 'received'
ORDER BY claim_id"""
show("Right: LAG with PARTITION BY claim_id", right)

avg_wrong = con.execute(f"SELECT ROUND(AVG(days_since_prev),1) FROM ({wrong}) t WHERE status = 'paid'").fetchone()[0]
avg_right = con.execute(f"SELECT ROUND(AVG(days_to_pay),1) FROM ({right}) t").fetchone()[0]
print(f"\nAverage days to pay on the paid rows, wrong version: {avg_wrong}   right version: {avg_right}")
