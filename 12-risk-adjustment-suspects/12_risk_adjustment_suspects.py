"""Post 12: a suspecting model trained on coded diagnoses learns who sees doctors, not who is sick.
Simulated members only. No real data."""
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import HistGradientBoostingClassifier

SEED = 0
rng = np.random.default_rng(SEED)
n = 100_000
age = rng.integers(18, 90, n)
bmi = rng.normal(29, 6, n)
p_true = 1 / (1 + np.exp(-(-4.2 + 0.035 * (age - 18) + 0.08 * (bmi - 29))))
diabetic = rng.binomial(1, p_true)                                    # the true condition
visits = rng.poisson(np.where(diabetic == 1, 3.5, 2.5))               # office visits this year
coded = diabetic * rng.binomial(1, 1 - np.exp(-0.45 * visits))        # a diagnosis gets coded mostly when the member is seen
metformin = rng.binomial(1, np.where(diabetic == 1, 0.55, 0.01))      # pharmacy claim
a1c_high = rng.binomial(1, np.where(diabetic == 1, 0.45, 0.03))       # lab result, when a lab was drawn
X = np.column_stack([age, bmi, visits, metformin, a1c_high])
uncoded_true = (diabetic == 1) & (coded == 0)
print(f"members {n:,}  diabetic {diabetic.mean():.1%}  coded {coded.mean():.1%}  diabetic but not coded {uncoded_true.mean():.1%}")

idx = np.arange(n)
tr, te = train_test_split(idx, test_size=0.5, random_state=SEED)
k = 1_000                                                              # charts the team can review

def review(chosen):
    already = coded[chosen].sum(); new = uncoded_true[chosen].sum()
    return already, new, len(chosen) - already - new

rows = {}
# A: train on "is it coded?", send the top 1,000 to chart review.
m_coded = HistGradientBoostingClassifier(random_state=SEED).fit(X[tr], coded[tr])
s = m_coded.predict_proba(X[te])[:, 1]
rows["A: coded label, all members"] = review(te[np.argsort(-s)[:k]])
# B: same model, score only members with no diagnosis coded.
unc = te[coded[te] == 0]
s_unc = m_coded.predict_proba(X[unc])[:, 1]
rows["B: coded label, uncoded only"] = review(unc[np.argsort(-s_unc)[:k]])
# C: label 2,000 random charts from the training half by chart review, train on the true condition, score uncoded only.
lab = rng.choice(tr, 2_000, replace=False)
m_chart = HistGradientBoostingClassifier(random_state=SEED, max_depth=3).fit(X[lab], diabetic[lab])
s_c = m_chart.predict_proba(X[unc])[:, 1]
rows["C: chart-review label, uncoded"] = review(unc[np.argsort(-s_c)[:k]])

print(f"\nReview {k:,} charts (test half)")
print(f"{'':<34}{'already coded':>15}{'new condition':>15}{'not diabetic':>14}")
for name, (a, b, c) in rows.items():
    print(f"{name:<34}{a:>15,}{b:>15,}{c:>14,}")
print(f"\nMean visits in each list: A {visits[te[np.argsort(-s)[:k]]].mean():.1f}, "
      f"B {visits[unc[np.argsort(-s_unc)[:k]]].mean():.1f}, C {visits[unc[np.argsort(-s_c)[:k]]].mean():.1f}  "
      f"(uncoded diabetics average {visits[uncoded_true].mean():.1f})")
