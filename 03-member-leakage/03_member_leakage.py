"""Post 3: a random split by claim puts the same member in training and test; split by member instead.
Simulated claims only. No real data."""
import numpy as np
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

SEED = 0
rng = np.random.default_rng(SEED)
M = 4000                                           # members
per = rng.poisson(12, M) + 1                        # claims per member
member = np.repeat(np.arange(M), per)
age = rng.integers(18, 90, M); zipc = rng.integers(0, 400, M); tenure = rng.integers(1, 120, M)
u = rng.normal(0, 2.0, M)                           # some members are simply riskier than others
billed = rng.normal(size=len(member))
eta = -3.4 + 0.4 * billed + u[member]
y = rng.binomial(1, 1 / (1 + np.exp(-eta)))
# Age, zip and tenure never change for a member, so together they act like an ID the model can memorize.
X = np.column_stack([billed, age[member], zipc[member], tenure[member]])
print(f"claims {len(y):,}  members {M:,}  overpaid rate {y.mean():.1%}")

models = {
    "Logistic regression": lambda: LogisticRegression(max_iter=2000),
    "Random forest": lambda: RandomForestClassifier(n_estimators=200, min_samples_leaf=5, n_jobs=-1, random_state=SEED),
    "Boosted trees": lambda: HistGradientBoostingClassifier(random_state=SEED),
}
idx = np.arange(len(y))
splits = {
    "random split by claim": train_test_split(idx, test_size=0.3, random_state=SEED),
    "split by member": next(GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=SEED).split(X, y, groups=member)),
}
print(f"\n{'':<26}" + "".join(f"{k:>24}" for k in splits))
shared = {k: len(set(member[te]) & set(member[tr])) / len(set(member[te])) for k, (tr, te) in splits.items()}
print(f"{'test members also in train':<26}" + "".join(f"{shared[k]:>24.0%}" for k in splits))
for name, make in models.items():
    out = []
    for k, (tr, te) in splits.items():
        m = make().fit(X[tr], y[tr])
        out.append(roc_auc_score(y[te], m.predict_proba(X[te])[:, 1]))
    print(f"{name:<26}" + "".join(f"{a:>24.3f}" for a in out))
