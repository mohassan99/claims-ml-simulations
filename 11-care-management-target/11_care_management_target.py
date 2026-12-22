"""Post 11: in care management, what the model predicts matters more than how well it predicts it.
Predicting next-year cost fills the outreach list with members whose costs can't be avoided.
Simulated members only. No real data."""
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import HistGradientBoostingRegressor

SEED = 0
rng = np.random.default_rng(SEED)
n = 100_000
chronic = rng.poisson(1.0, n)                         # number of chronic conditions
pdc = rng.beta(5, 2, n)                               # proportion of days covered (medication adherence)
gap = (pdc < 0.8) & (chronic > 0)                     # chronic condition with poor adherence
special = rng.binomial(1, 0.03, n)                    # dialysis or active cancer: high cost, little of it avoidable
age = rng.integers(18, 90, n)

def year():
    """One year of avoidable admissions and total cost, from the same members."""
    adm_rate = np.exp(-4.0 + 0.6 * chronic + 1.8 * gap)
    avoidable = rng.poisson(adm_rate)
    routine = 2_000 * np.exp(0.35 * chronic) * rng.lognormal(0, 0.5, n)
    unavoidable = special * 35_000 * rng.lognormal(0, 0.4, n)
    return avoidable, routine + unavoidable + avoidable * 12_000

prior_adm, prior_cost = year()
next_adm, next_cost = year()
X = np.column_stack([prior_cost, prior_adm, chronic, pdc, special, age])
idx = np.arange(n)
tr, te = train_test_split(idx, test_size=0.5, random_state=SEED)

cost_model = HistGradientBoostingRegressor(random_state=SEED).fit(X[tr], np.log1p(next_cost[tr]))
adm_model = HistGradientBoostingRegressor(loss="poisson", random_state=SEED).fit(X[tr], next_adm[tr])
scores = {"Predict next-year cost": cost_model.predict(X[te]),
          "Predict avoidable admissions": adm_model.predict(X[te])}

k = int(0.02 * len(te))
print(f"members {n:,}  test {len(te):,}  outreach list = top 2% ({k:,} members)")
print(f"test-set avoidable admissions next year: {next_adm[te].sum():,}\n")
print(f"{'':<32}{'avoidable adm.':>16}{'share of all':>14}{'dialysis/cancer':>17}{'avg chronic':>13}")
for name, s in scores.items():
    top = te[np.argsort(-s)[:k]]
    print(f"{name:<32}{next_adm[top].sum():>16,}{next_adm[top].sum() / next_adm[te].sum():>14.0%}"
          f"{special[top].mean():>17.0%}{chronic[top].mean():>13.2f}")
# A list of members chosen at random, for scale.
rand = rng.choice(te, k, replace=False)
print(f"{'Random 2%':<32}{next_adm[rand].sum():>16,}{next_adm[rand].sum() / next_adm[te].sum():>14.0%}"
      f"{special[rand].mean():>17.0%}{chronic[rand].mean():>13.2f}")
