"""Post 7: a supervised model only finds the schemes it was trained on. An unsupervised anomaly score can surface a new one.
Simulated claims only. No real data."""
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest

SEED = 0
rng = np.random.default_rng(SEED)
n = 100_000
units = rng.poisson(3, n) + 1.0
billed_per_unit = rng.lognormal(4.0, 0.3, n)
visits_30d = rng.poisson(2, n) + 0.0
distance_miles = rng.gamma(2.0, 6.0, n)
oon = rng.binomial(1, 0.2, n) + 0.0

# Known scheme (labeled by past audits): high units, out of network.
known = (rng.random(n) < 0.012)
units[known] += rng.poisson(6, known.sum()); oon[known] = 1
# New scheme (never audited, so no labels): many visits, members far from the provider, normal units.
new = (~known) & (rng.random(n) < 0.004)
visits_30d[new] += rng.poisson(4, new.sum()); distance_miles[new] += rng.gamma(3.0, 8.0, new.sum())

X = np.column_stack([units, billed_per_unit, visits_30d, distance_miles, oon])
y_label = known.astype(int)                 # what the audit history says
idx = np.arange(n)
tr, te = train_test_split(idx, test_size=0.4, random_state=SEED)
print(f"claims {n:,}  known scheme {known.mean():.1%}  new scheme {new.mean():.1%} (unlabeled)")

sup = HistGradientBoostingClassifier(random_state=SEED).fit(X[tr], y_label[tr])
iso = IsolationForest(n_estimators=300, random_state=SEED).fit(X[tr])     # uses no labels
s_sup = sup.predict_proba(X[te])[:, 1]
s_iso = -iso.score_samples(X[te])                                          # higher = more unusual

k = int(0.02 * len(te))
def found(score, mask):
    top = np.argsort(-score)[:k]
    return mask[te][top].sum(), mask[te].sum()

print(f"\nReview capacity: top 2% of test claims ({k:,})")
print(f"{'':<34}{'known scheme':>16}{'new scheme':>14}")
for label, s in (("supervised model (audit labels)", s_sup), ("isolation forest (no labels)", s_iso)):
    a, A = found(s, known); b, B = found(s, new)
    print(f"{label:<34}{f'{a}/{A} ({a/A:.0%})':>16}{f'{b}/{B} ({b/B:.0%})':>14}")
# Split the same capacity: 1.5% from the supervised model, 0.5% from the anomaly score not already picked.
k1, k2 = int(0.015 * len(te)), k - int(0.015 * len(te))
pick = list(np.argsort(-s_sup)[:k1]); chosen = set(pick)
for i in np.argsort(-s_iso):
    if len(pick) == k: break
    if i not in chosen: pick.append(i); chosen.add(i)
pick = np.array(pick)
a, A = known[te][pick].sum(), known[te].sum(); b, B = new[te][pick].sum(), new[te].sum()
print(f"{'1.5% supervised + 0.5% anomaly':<34}{f'{a}/{A} ({a/A:.0%})':>16}{f'{b}/{B} ({b/B:.0%})':>14}")
added = pick[k1:]
hit = (known[te][added] | new[te][added]).mean()
print(f"\nOf the {len(added)} claims added by the anomaly score, {hit:.0%} belonged to either scheme; the rest were just unusual.")
