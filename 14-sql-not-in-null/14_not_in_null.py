"""Post 14: NOT IN vs NOT EXISTS when NULLs are present.
Runs on SQLite (built into Python). Made-up rows, no real data."""
import sqlite3

con = sqlite3.connect(":memory:")
con.executescript("""
CREATE TABLE received (claim_id TEXT);
CREATE TABLE paid (claim_id TEXT);
INSERT INTO received VALUES ('C1'), ('C2'), ('C3'), ('C4'), (NULL);
INSERT INTO paid VALUES ('C1'), ('C3');
""")

NOT_IN = "SELECT claim_id FROM received WHERE claim_id NOT IN (SELECT claim_id FROM paid) ORDER BY 1"
NOT_EXISTS = """SELECT r.claim_id FROM received r
WHERE NOT EXISTS (SELECT 1 FROM paid p WHERE p.claim_id = r.claim_id) ORDER BY 1"""
NOT_IN_FIXED = """SELECT claim_id FROM received
WHERE claim_id NOT IN (SELECT claim_id FROM paid WHERE claim_id IS NOT NULL) ORDER BY 1"""

def run(label, q):
    rows = [r[0] for r in con.execute(q)]
    print(f"  {label:<40}{rows}")

print("1) No NULL in paid. One received row has a NULL claim_id.")
run("NOT IN", NOT_IN)
run("NOT EXISTS", NOT_EXISTS)

con.execute("INSERT INTO paid VALUES (NULL)")
print("\n2) Add one paid row with a NULL claim_id.")
run("NOT IN", NOT_IN)
run("NOT EXISTS", NOT_EXISTS)
run("NOT IN ... WHERE claim_id IS NOT NULL", NOT_IN_FIXED)

print("\nWhy: 'C2' NOT IN ('C1', 'C3', NULL) means C2<>C1 AND C2<>C3 AND C2<>NULL.")
print("     C2<>NULL is UNKNOWN, so the whole test is UNKNOWN, and WHERE keeps only TRUE rows.")
for expr in ("'C2' <> NULL", "'C2' NOT IN ('C1','C3',NULL)", "NULL NOT IN ('C1','C3')"):
    v = con.execute(f"SELECT {expr}").fetchone()[0]
    print(f"     SELECT {expr:<30} -> {v}   (None = UNKNOWN)")
