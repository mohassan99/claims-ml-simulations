"""Post 6: a model trained on last year's claims decays when billing behavior changes. Test on later periods and monitor.
Simulated claims only. No real data."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

SEED = 0
rng = np.random.default_rng(SEED)
quarters = ["2025Q1", "2025Q2", "2025Q3", "2025Q4", "2026Q1", "2026Q2"]
per_q = 30_000

def make_quarter(q):
    units = rng.poisson(3, per_q) + 1
    telehealth = rng.binomial(1, 0.10 + 0.08 * q, per_q)         # telehealth share grows every quarter
    oon = rng.binomial(1, 0.2, per_q)
    billed_z = rng.normal(size=per_q)
    # Up to 2025Q3 the overpayment pattern is high units in person.
    # From 2025Q4 a new scheme appears: high-billed telehealth claims.
    new_scheme = 1.0 if q >= 3 else 0.0
    eta = (-5.6 + 0.8 * (units - 4) + 1.0 * oon
           + new_scheme * 3.5 * telehealth * (billed_z > 0.8))
    y = rng.binomial(1, 1 / (1 + np.exp(-eta)))
    return np.column_stack([units, telehealth, oon, billed_z]), y

data = [make_quarter(q) for q in range(len(quarters))]
# Train on 70% of 2025Q1-Q2; keep the other 30% as a same-period holdout.
Xall = np.vstack([data[0][0], data[1][0]]); yall = np.concatenate([data[0][1], data[1][1]])
hold = rng.random(len(yall)) < 0.3
Xtr, ytr = Xall[~hold], yall[~hold]
model = HistGradientBoostingClassifier(random_state=SEED).fit(Xtr, ytr)
print("Model trained on 2025Q1-Q2 claims, never retrained.\n")

def psi(expected, actual, bins=10):
    """Population stability index on a 0/1 or continuous input."""
    if set(np.unique(expected)) <= {0, 1}:
        e = np.array([1 - expected.mean(), expected.mean()]); a = np.array([1 - actual.mean(), actual.mean()])
    else:
        edges = np.quantile(expected, np.linspace(0, 1, bins + 1)); edges[0], edges[-1] = -np.inf, np.inf
        e = np.histogram(expected, edges)[0] / len(expected); a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, 1e-6, None), np.clip(a, 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))

def caught(y, p, frac=0.02):
    top = np.argsort(-p)[: int(frac * len(p))]
    return y[top].sum() / y.sum()

ph = model.predict_proba(Xall[hold])[:, 1]
print(f"{'period':<16}{'overpaid':>9}{'AUC':>7}{'caught in top 2%':>18}{'telehealth share':>18}{'PSI telehealth':>16}")
print(f"{'2025Q1-Q2 hold':<16}{yall[hold].mean():>9.1%}{roc_auc_score(yall[hold], ph):>7.3f}{caught(yall[hold], ph):>18.0%}"
      f"{Xall[hold][:, 1].mean():>18.0%}{psi(Xtr[:, 1], Xall[hold][:, 1]):>16.3f}")
for q in range(2, len(quarters)):
    X, y = data[q]
    p = model.predict_proba(X)[:, 1]
    print(f"{quarters[q]:<16}{y.mean():>9.1%}{roc_auc_score(y, p):>7.3f}{caught(y, p):>18.0%}"
          f"{X[:, 1].mean():>18.0%}{psi(Xtr[:, 1], X[:, 1]):>16.3f}")

# Retrain on the most recent two quarters before scoring 2026Q2.
Xr = np.vstack([data[3][0], data[4][0]]); yr = np.concatenate([data[3][1], data[4][1]])
re = HistGradientBoostingClassifier(random_state=SEED).fit(Xr, yr)
X, y = data[5]
p_old, p_new = model.predict_proba(X)[:, 1], re.predict_proba(X)[:, 1]
print(f"\n2026Q2, old model:                         AUC {roc_auc_score(y, p_old):.3f}  caught in top 2% {caught(y, p_old):.0%}")
print(f"2026Q2, retrained on 2025Q4-2026Q1 claims:  AUC {roc_auc_score(y, p_new):.3f}  caught in top 2% {caught(y, p_new):.0%}")
print("\nPSI rule of thumb: under 0.10 stable, 0.10-0.25 watch, over 0.25 investigate.")
