"""Random forest vs XGBoost on simulated claims: more trees, and wrong labels."""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import log_loss, roc_auc_score
from xgboost import XGBClassifier

rng = np.random.default_rng(16)
N, N_TRAIN, FLIP = 40_000, 10_000, 0.10

# Eight claim-level inputs (standardized) and a true denial probability
# with straight-line effects, an interaction and a threshold.
X = rng.normal(size=(N, 8))
score = (-1.6 + 0.7 * X[:, 0] - 0.5 * X[:, 1] + 0.4 * X[:, 2]
         + 1.0 * (X[:, 3] > 0.5) * (X[:, 4] > 0) + 0.8 * (X[:, 5] > 1))
y = (rng.random(N) < 1 / (1 + np.exp(-score))).astype(int)
Xtr, Xte, ytr, yte = X[:N_TRAIN], X[N_TRAIN:], y[:N_TRAIN], y[N_TRAIN:]
wrong = rng.random(N_TRAIN) < FLIP          # 10% of training labels flipped
ynoisy = np.where(wrong, 1 - ytr, ytr)      # test labels stay correct


def rf(n):
    return RandomForestClassifier(n_estimators=n, n_jobs=-1, random_state=0)


def xgb(n):
    return XGBClassifier(n_estimators=n, learning_rate=0.1, max_depth=4,
                         n_jobs=-1, random_state=0)


print(f"Test claims: {len(yte):,}  Denied: {yte.mean():.1%}\n")
print(f"{'labels':<10}{'trees':>6}  {'model':<14}{'AUC':>6}{'log loss':>10}")
for labels, target in (("correct", ytr), ("10% wrong", ynoisy)):
    for trees in (100, 300, 1000, 2000):
        for name, make in (("random forest", rf), ("xgboost", xgb)):
            p = make(trees).fit(Xtr, target).predict_proba(Xte)[:, 1]
            print(f"{labels:<10}{trees:>6}  {name:<14}{roc_auc_score(yte, p):>6.3f}"
                  f"{log_loss(yte, p):>10.3f}")

# Early stopping: hold out 2,000 training claims to choose the number of trees.
print("\nXGBoost with early stopping")
for labels, target in (("correct", ytr), ("10% wrong", ynoisy)):
    m = XGBClassifier(n_estimators=2000, learning_rate=0.1, max_depth=4,
                      early_stopping_rounds=50, n_jobs=-1, random_state=0)
    m.fit(Xtr[:8000], target[:8000],
          eval_set=[(Xtr[8000:], target[8000:])], verbose=False)
    auc = roc_auc_score(yte, m.predict_proba(Xte)[:, 1])
    print(f"{labels:<10} stopped at {m.best_iteration + 1} trees, AUC {auc:.3f}")
