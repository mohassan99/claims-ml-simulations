"""Post 13: auto-approving prior authorization requests. One overall error target can hide a much
worse error rate in one service type. The model only approves; everything else goes to a clinical reviewer.
Simulated requests only. No real data."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

SEED = 0
rng = np.random.default_rng(SEED)
types = ["Imaging", "Outpatient surgery", "Home health", "DME"]   # DME = durable medical equipment
mix = [0.50, 0.20, 0.15, 0.15]
base = {"Imaging": 3.2, "Outpatient surgery": 2.2, "Home health": 1.6, "DME": 1.0}  # log-odds of approval

def make(n):
    t = rng.choice(len(types), n, p=mix)
    docs = rng.beta(4, 2, n)                     # share of required documentation attached
    dx_match = rng.binomial(1, 0.85, n)          # diagnosis supports the service
    prov = rng.beta(18, 2, n)                    # provider's past approval rate
    b = np.array([base[types[i]] for i in t])
    z = b + 7.0 * (docs - 0.67) + 3.0 * (dx_match - 0.85) + 20 * (prov - 0.9)
    approved = rng.binomial(1, 1 / (1 + np.exp(-z)))
    X = np.column_stack([t, docs, dx_match, prov])
    return X, approved, t

Xtr, ytr, _ = make(60_000)
Xva, yva, tva = make(30_000)
Xte, yte, tte = make(30_000)
model = HistGradientBoostingClassifier(categorical_features=[0], random_state=SEED).fit(Xtr, ytr)
pva, pte = model.predict_proba(Xva)[:, 1], model.predict_proba(Xte)[:, 1]
TARGET = 0.02   # at most 2% of auto-approved requests would have been denied by a reviewer

def pick(p, y):
    """Lowest threshold whose auto-approved set has a would-deny rate <= TARGET."""
    for th in np.arange(0.50, 1.0, 0.0025):
        sel = p >= th
        if sel.sum() and (1 - y[sel].mean()) <= TARGET:
            return th
    return 1.0

def report(label, th_of):
    print(f"\n{label}")
    print(f"{'service type':<20}{'threshold':>10}{'auto-approved':>15}{'would-deny rate':>17}")
    sel_all = np.zeros(len(yte), bool)
    for i, name in enumerate(types):
        g = tte == i; th = th_of(i); sel = g & (pte >= th); sel_all |= sel
        err = 1 - yte[sel].mean() if sel.sum() else float('nan')
        print(f"{name:<20}{th:>10.3f}{sel.sum() / g.sum():>15.0%}{err:>17.1%}")
    print(f"{'All requests':<20}{'':>10}{sel_all.mean():>15.0%}{1 - yte[sel_all].mean():>17.1%}")

print(f"requests: train 60,000, validation 30,000, test 30,000. Approval rate {yte.mean():.1%}")
for i, name in enumerate(types):
    print(f"  {name:<20} share {np.mean(tte == i):.0%}  approval rate {yte[tte == i].mean():.1%}")
th_global = pick(pva, yva)
report(f"One threshold for all (chosen on validation so the overall rate is <= {TARGET:.0%})", lambda i: th_global)
th_type = {i: pick(pva[tva == i], yva[tva == i]) for i in range(len(types))}
report(f"One threshold per service type (each chosen so its own rate is <= {TARGET:.0%})", lambda i: th_type[i])
print("\nRequests not auto-approved go to a nurse or physician reviewer. The model never denies.")
