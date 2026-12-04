"""Post 2: class weights keep the ranking (AUC) but inflate probabilities; recalibrate before using a cost-based cutoff.
Simulated claims only. No real data."""
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss

SEED = 0
rng = np.random.default_rng(SEED)
n = 100_000
X = rng.normal(size=(n, 3))
eta = -5.2 + 1.2 * X[:, 0] + 0.8 * X[:, 1] + 0.5 * X[:, 2]
y = rng.binomial(1, 1 / (1 + np.exp(-eta)))
Xtr, Xrest, ytr, yrest = train_test_split(X, y, test_size=0.6, stratify=y, random_state=SEED)
Xva, Xte, yva, yte = train_test_split(Xrest, yrest, test_size=40_000 / 60_000, stratify=yrest, random_state=SEED)
print(f"claims {n:,}  overpaid rate {y.mean():.2%}  test claims {len(yte):,}  test overpaid {yte.sum()}")

plain = LogisticRegression(max_iter=1000).fit(Xtr, ytr)
weighted = LogisticRegression(max_iter=1000, class_weight="balanced").fit(Xtr, ytr)
p_plain = plain.predict_proba(Xte)[:, 1]
p_w = weighted.predict_proba(Xte)[:, 1]

# Platt scaling: fit a logistic regression on the weighted model's score, using the validation set.
logit = lambda p: np.log(p / (1 - p))
s_va = logit(weighted.predict_proba(Xva)[:, 1]).reshape(-1, 1)
platt = LogisticRegression(C=1e6).fit(s_va, yva)
p_rec = platt.predict_proba(logit(p_w).reshape(-1, 1))[:, 1]
print(f"Platt fit: slope {platt.coef_[0][0]:.3f}, intercept {platt.intercept_[0]:.3f}")

print(f"\nAUC  plain {roc_auc_score(yte, p_plain):.3f}   weighted {roc_auc_score(yte, p_w):.3f}")
print(f"Mean predicted chance  plain {p_plain.mean():.1%}  weighted {p_w.mean():.1%}  recalibrated {p_rec.mean():.1%}  actual {yte.mean():.1%}")
print(f"Brier score  plain {brier_score_loss(yte, p_plain):.4f}  weighted {brier_score_loss(yte, p_w):.4f}  recalibrated {brier_score_loss(yte, p_rec):.4f}")

print("\nReliability by rank of the weighted score (test claims)")
print(f"{'group':<14}{'claims':>8}{'weighted says':>15}{'recalibrated':>14}{'actual':>9}")
order = np.argsort(-p_w)
edges = [(0, .02, "top 2%"), (.02, .05, "2% to 5%"), (.05, .10, "5% to 10%"), (.10, .30, "10% to 30%"), (.30, 1, "bottom 70%")]
for lo, hi, label in edges:
    idx = order[int(lo * len(yte)):int(hi * len(yte))]
    print(f"{label:<14}{len(idx):>8,}{p_w[idx].mean():>15.1%}{p_rec[idx].mean():>14.1%}{yte[idx].mean():>9.1%}")

review, recover, cutoff = 50, 1000, 0.05   # assumptions: replace with your own
print(f"\nCutoff {cutoff:.0%} = review ${review} / recovery ${recover:,}")
for label, p in (("weighted, uncorrected", p_w), ("weighted, recalibrated", p_rec), ("plain, unweighted", p_plain)):
    flag = p >= cutoff
    caught = int((flag & (yte == 1)).sum())
    net = caught * recover - int(flag.sum()) * review
    print(f"  {label:<24}flagged {int(flag.sum()):>6,}  caught {caught:>4}  net ${net:>10,}")
