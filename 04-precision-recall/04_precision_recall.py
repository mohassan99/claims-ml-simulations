"""Post 4: with rare overpayments, ROC AUC can rank models the wrong way. Judge by precision at your review capacity.
Simulated claims only. No real data."""
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score

SEED = 0
rng = np.random.default_rng(SEED)
n = 200_000
broad = rng.normal(size=(n, 3))                      # mild signals spread across all claims
flag = rng.binomial(1, 0.004, n)                     # a sharp pattern in 0.4% of claims
eta = -6.0 + 0.9 * broad[:, 0] + 0.6 * broad[:, 1] + 0.4 * broad[:, 2] + 4.5 * flag
y = rng.binomial(1, 1 / (1 + np.exp(-eta)))
noisy_broad = broad + rng.normal(0, 0.8, size=broad.shape)   # model B sees the broad signals less clearly
XA = broad                                            # model A: broad signals only, measured well
XB = np.column_stack([noisy_broad, flag])             # model B: noisier broad signals, plus the sharp pattern
idx = np.arange(n)
tr, te = train_test_split(idx, test_size=0.5, stratify=y, random_state=SEED)
print(f"claims {n:,}  overpaid rate {y.mean():.2%}  test claims {len(te):,}  test overpaid {y[te].sum()}")

pA = LogisticRegression(max_iter=1000).fit(XA[tr], y[tr]).predict_proba(XA[te])[:, 1]
pB = LogisticRegression(max_iter=1000).fit(XB[tr], y[tr]).predict_proba(XB[te])[:, 1]
yt = y[te]

def at_top(p, frac):
    k = int(frac * len(p))
    top = np.argsort(-p)[:k]
    return k, int(yt[top].sum()), yt[top].mean(), yt[top].sum() / yt.sum()

print(f"\n{'':<30}{'Model A':>12}{'Model B':>12}")
print(f"{'ROC AUC':<30}{roc_auc_score(yt, pA):>12.3f}{roc_auc_score(yt, pB):>12.3f}")
print(f"{'PR AUC (average precision)':<30}{average_precision_score(yt, pA):>12.3f}{average_precision_score(yt, pB):>12.3f}")
for frac in (0.005, 0.01, 0.05):
    kA, cA, precA, recA = at_top(pA, frac); kB, cB, precB, recB = at_top(pB, frac)
    print(f"\nReview top {frac:.1%} ({kA:,} claims)")
    print(f"{'  overpaid found':<30}{cA:>12,}{cB:>12,}")
    print(f"{'  precision':<30}{precA:>12.1%}{precB:>12.1%}")
    print(f"{'  share of all overpaid':<30}{recA:>12.1%}{recB:>12.1%}")
print(f"\nBaseline: picking claims at random gives precision {yt.mean():.2%}")
