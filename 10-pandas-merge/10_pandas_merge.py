"""Post 10: a pandas merge that quietly duplicates claims and inflates paid dollars, and two arguments that catch it.
Made-up rows, no real data."""
import pandas as pd

claims = pd.DataFrame({
    "claim_id": ["C1", "C2", "C3", "C4"],
    "provider_id": ["P1", "P2", "P2", "P3"],
    "paid": [100.0, 250.0, 400.0, 75.0],
})
# Provider file with one provider listed twice (an address change kept as a second row).
providers = pd.DataFrame({
    "provider_id": ["P1", "P2", "P2", "P4"],
    "specialty": ["Cardiology", "Orthopedics", "Orthopedics", "Dermatology"],
    "address": ["1 Main St", "9 Oak Ave", "22 Pine Rd", "5 Elm St"],
})

merged = claims.merge(providers, on="provider_id", how="left")
print(f"claims rows {len(claims)}, after merge {len(merged)}")
print(f"total paid before {claims['paid'].sum():,.0f}, after {merged['paid'].sum():,.0f}")
print(merged.to_string(index=False))

# Catch it: validate fails loudly when the right side has duplicate keys.
try:
    claims.merge(providers, on="provider_id", how="left", validate="many_to_one")
except pd.errors.MergeError as e:
    print("\nvalidate='many_to_one' raised MergeError:", str(e).splitlines()[0])

# Catch the other problem: indicator shows claims whose provider isn't in the file.
# drop_duplicates keeps the first row per provider; in real work, decide which row is current on purpose.
check = claims.merge(providers.drop_duplicates("provider_id"), on="provider_id", how="left", indicator=True)
print("\nindicator=True after de-duplicating providers:")
print(check[["claim_id", "provider_id", "_merge"]].to_string(index=False))
print(f"rows {len(check)}, total paid {check['paid'].sum():,.0f}")
