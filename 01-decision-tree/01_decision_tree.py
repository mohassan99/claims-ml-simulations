"""Post 1: a shallow decision tree reads as IF/THEN rules; an unlimited tree memorizes.
Simulated claims only. No real data."""
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import roc_auc_score

SEED = 0
rng = np.random.default_rng(SEED)
n = 60_000
billed = rng.normal(size=n)                    # billed amount, in SDs above average
repeat = rng.binomial(1, 0.10, n)              # same-day repeat claim
oon = rng.binomial(1, 0.20, n)                 # out of network
weekend = rng.binomial(1, 0.15, n)             # noise input
age = rng.normal(size=n)                       # noise input
lines = rng.normal(size=n)                     # noise input
# True rule: risk jumps when a repeat claim is also billed high; out of network adds risk.
eta = -4.3 + 0.5 * billed + 3.0 * repeat * (billed > 0.5) + 0.8 * oon
y = rng.binomial(1, 1 / (1 + np.exp(-eta)))
names = ["billed_z", "same_day_repeat", "out_of_network", "weekend", "age", "claim_lines"]
X = np.column_stack([billed, repeat, oon, weekend, age, lines])
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.4, stratify=y, random_state=SEED)
print(f"claims {n:,}  overpaid rate {y.mean():.1%}  test claims {len(yte):,}  test overpaid {yte.sum()}")

auc = lambda m, A, b: roc_auc_score(b, m.predict_proba(A)[:, 1])
lr = LogisticRegression(max_iter=1000).fit(Xtr, ytr)
print(f"\nLogistic regression  test AUC {auc(lr, Xte, yte):.3f}")
print("\nDepth limit (min_samples_leaf=200 unless noted)")
for d in (2, 3, 4, 6, None):
    leaf = 200 if d else 1
    t = DecisionTreeClassifier(max_depth=d, min_samples_leaf=leaf, random_state=SEED).fit(Xtr, ytr)
    print(f"  depth {str(d):>4}  train AUC {auc(t, Xtr, ytr):.3f}  test AUC {auc(t, Xte, yte):.3f}"
          + ("  (no limit, leaf size 1)" if d is None else ""))

tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=200, random_state=SEED).fit(Xtr, ytr)
print("\nDepth-3 tree rules:\n" + export_text(tree, feature_names=names, show_weights=True))
leaf_id = tree.apply(Xte)
print("Leaves on the test claims (sorted by overpaid rate):")
rows = []
for l in np.unique(leaf_id):
    m = leaf_id == l
    rows.append((yte[m].mean(), l, m.sum(), yte[m].sum()))
for rate, l, cnt, pos in sorted(rows, reverse=True)[:4]:
    print(f"  leaf {l:>2}: {cnt:>6,} claims  {rate:5.1%} overpaid  {pos / yte.sum():5.1%} of all overpaid")
top = np.isin(leaf_id, [r[1] for r in sorted(rows, reverse=True)[:2]])
print(f"  top two leaves: {top.mean():.1%} of claims, {yte[top].sum() / yte.sum():.1%} of overpaid claims; "
      f"everything else {yte[~top].mean():.1%} overpaid")

print("\nStability: depth-3 tree refit on 50 random samples of 3,000 training claims")
rs = np.random.default_rng(1)
aucs, roots = [], []
for _ in range(50):
    i = rs.choice(len(ytr), 3000, replace=False)
    t = DecisionTreeClassifier(max_depth=3, min_samples_leaf=50, random_state=SEED).fit(Xtr[i], ytr[i])
    aucs.append(auc(t, Xte, yte)); roots.append(names[t.tree_.feature[0]])
print(f"  test AUC min {min(aucs):.3f}  max {max(aucs):.3f}")
print("  first split:", {r: roots.count(r) for r in sorted(set(roots))})
