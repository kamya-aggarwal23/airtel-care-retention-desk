
import pandas as pd
from pathlib import Path
from guards import guard, RateLimiter

# Project paths
ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs"
OUTPUTS.mkdir(exist_ok=True)

# 1. Run guard tests
df = pd.read_csv(ROOT / "data" / "guard_tests.csv")

df["got"] = df["text"].apply(guard)
df["pass"] = df["expected"] == df["got"]

guard_results = df[["test_id", "expected", "got", "pass"]]
guard_results.to_csv(OUTPUTS / "guard_results.csv", index=False)

# 2. Run rate limiter tests
timestamps = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 59, 60, 61, 70]

limiter = RateLimiter(max_calls=10, window_seconds=60)

rate_results = []

for index, timestamp in enumerate(timestamps):
    allowed = limiter.allow(timestamp)

    rate_results.append({
        "index": index,
        "timestamp": timestamp,
        "allowed": allowed
    })

rate_df = pd.DataFrame(rate_results)
rate_df.to_csv(OUTPUTS / "rate_limit_results.csv", index=False)

print("Guard results:")
print(guard_results.to_string(index=False))
print("\nGuard tests passed:", guard_results["pass"].sum(), "/", len(guard_results))

print("\nRate limiter results:")
print(rate_df.to_string(index=False))
