"""Post 5: SHAP turns one flagged claim's score into reasons a reviewer can check, and shows where those reasons mislead.
Simulated claims only. No real data."""
import numpy as np
import shap
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score

SEED = 0
rng = np.random.default_rng(SEED)
n = 40_000
units = rng.poisson(3, n) + 1                                   # units billed
billed = units * rng.lognormal(4.0, 0.25, n)                    # billed amount, driven by units
modifier_25 = rng.binomial(1, 0.15, n)                          # modifier 25 on the claim
days_since_last = rng.exponential(30, n)                        # days since the member's last visit
provider_rate = rng.beta(2, 30, n)                              # provider's past overpayment rate
weekend = rng.binomial(1, 0.15, n)                              # no effect on risk
eta = (-5.2 + 0.5 * (units - 4) + 2.2 * modifier_25 * (days_since_last < 7)
       + 15.0 * (provider_rate - 0.06))
y = rng.binomial(1, 1 / (1 + np.exp(-eta)))
names = ["units", "billed_amount", "modifier_25", "days_since_last_visit", "provider_past_rate", "weekend"]
X = np.column_stack([units, billed, modifier_25, days_since_last, provider_rate, weekend])
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=SEED)
model = GradientBoostingClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, min_samples_leaf=50, random_state=SEED).fit(Xtr, ytr)
p = model.predict_proba(Xte)[:, 1]
print(f"claims {n:,}  overpaid rate {y.mean():.1%}  test AUC {roc_auc_score(yte, p):.3f}")

explainer = shap.TreeExplainer(model)
sv = explainer.shap_values(Xte)                                 # log-odds contributions
base = float(np.ravel(explainer.expected_value)[0])

print("\nAverage size of each input's contribution (mean |SHAP|, log-odds):")
for i in np.argsort(-np.abs(sv).mean(0)):
    print(f"  {names[i]:<24}{np.abs(sv[:, i]).mean():.3f}")

# One flagged claim: the 10th-highest score in the test set (a typical top flag, not the single extreme).
j = np.argsort(-p)[9]
to_p = lambda z: 1 / (1 + np.exp(-z))
print(f"\nOne flagged claim: score {p[j]:.1%}  (average claim {to_p(base):.1%})  actually overpaid: {bool(yte[j])}")
for i in np.argsort(-np.abs(sv[j])):
    val = Xte[j, i]
    shown = f"{val:.0f}" if names[i] in ("units", "modifier_25", "weekend") else (f"${val:,.0f}" if names[i] == "billed_amount" else (f"{val:.1f}" if names[i] == "days_since_last_visit" else f"{val:.1%}"))
    print(f"  {names[i]:<24}{shown:>10}   {sv[j, i]:+.2f}")
print(f"  check: base {base:+.2f} + contributions {sv[j].sum():+.2f} = {base + sv[j].sum():+.2f} log-odds -> {to_p(base + sv[j].sum()):.1%}")

r = np.corrcoef(X[:, 0], X[:, 1])[0, 1]
print(f"\nCorrelated inputs: units and billed amount correlate at r = {r:.2f}.")
print(f"Billed amount has no effect in the true rule, but gets mean |SHAP| {np.abs(sv[:, 1]).mean():.3f} "
      f"vs {np.abs(sv[:, 0]).mean():.3f} for units: the model splits credit between them.")
