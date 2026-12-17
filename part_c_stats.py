
from pathlib import Path

import pandas as pd


# Load cleaned ticket data
df = pd.read_csv("data/clean/tickets.csv")

# Use only closed tickets
closed = df[df["resolution_hours"].notna()].copy()
values = closed["resolution_hours"]

# Calculate descriptive statistics
descriptives = {
    "n": len(values),
    "mean": values.mean(),
    "median": values.median(),
    "std_sample": values.std(ddof=1),
    "std_population": values.std(ddof=0),
    "skew": values.skew(),
    "q1": values.quantile(0.25),
    "q3": values.quantile(0.75),
}

# Save descriptive statistics
output_dir = Path("outputs")
output_dir.mkdir(exist_ok=True)

pd.DataFrame(
    list(descriptives.items()),
    columns=["metric", "value"]
).to_csv(output_dir / "descriptives.csv", index=False)


# Calculate upper outlier counts using IQR
q1 = values.quantile(0.25)
q3 = values.quantile(0.75)
iqr = q3 - q1

outlier_results = []

for k in [1.0, 1.5, 3.0]:
    upper_fence = q3 + k * iqr
    count = (values > upper_fence).sum()

    outlier_results.append({
        "method": "IQR",
        "parameter": k,
        "count": int(count)
    })


# Calculate outliers using population z-score
population_mean = values.mean()
population_std = values.std(ddof=0)

z_scores = (values - population_mean) / population_std
z_outliers = (z_scores.abs() > 3).sum()

outlier_results.append({
    "method": "z-score",
    "parameter": 3,
    "count": int(z_outliers)
})

# Save outlier results
pd.DataFrame(outlier_results).to_csv(
    output_dir / "outliers.csv",
    index=False
)

print("Descriptive statistics:")
print(pd.DataFrame(list(descriptives.items()), columns=["metric", "value"]))

print("\nOutlier results:")
print(pd.DataFrame(outlier_results))



import numpy as np
import json


# TASK 2: SAMPLING

population_mean = values.mean()
population_city_shares = closed["city"].value_counts(normalize=True)

# 1. Simple Random Sampling
srs = closed.sample(400, random_state=7)

# 2. Stratified Sampling by city
stratified = (
    closed.groupby("city", group_keys=False)
    .sample(frac=400 / len(closed), random_state=7)
)

# 3. Convenience Sampling
convenience = (
    closed.sort_values(["city", "ticket_id"])
    .head(400)
)


# Calculate sampling metrics
sampling_results = []

samples = {
    "srs": srs,
    "stratified": stratified,
    "convenience": convenience
}

for method, sample in samples.items():

    sample_mean = sample["resolution_hours"].mean()
    mean_error = abs(sample_mean - population_mean)

    sample_city_shares = sample["city"].value_counts(normalize=True)

    all_cities = population_city_shares.index.union(
        sample_city_shares.index
    )

    city_tvd = 0.5 * sum(
        abs(
            population_city_shares.get(city, 0)
            - sample_city_shares.get(city, 0)
        )
        for city in all_cities
    )

    sampling_results.append({
        "method": method,
        "n": len(sample),
        "mean_error": mean_error,
        "city_tvd": city_tvd
    })


pd.DataFrame(sampling_results).to_csv(
    output_dir / "sampling.csv",
    index=False
)


# TASK 2: CENTRAL LIMIT THEOREM

rng = np.random.default_rng(42)

population_values = values.to_numpy()

sample_means = []

for _ in range(500):
    sample = rng.choice(
        population_values,
        size=50,
        replace=True
    )
    sample_means.append(sample.mean())

sample_means = pd.Series(sample_means)

empirical_sd = sample_means.std(ddof=0)
theoretical_se = values.std(ddof=0) / np.sqrt(50)

clt_results = {
    "empirical_sd_of_means": empirical_sd,
    "theoretical_se": theoretical_se,
    "ratio": empirical_sd / theoretical_se,
    "skew_of_means": sample_means.skew(),
    "skew_of_population": values.skew()
}

with open(output_dir / "clt.json", "w") as f:
    json.dump(clt_results, f, indent=4)

print("\nSampling results:")
print(pd.DataFrame(sampling_results))

print("\nCLT results:")
print(json.dumps(clt_results, indent=4))




from scipy import stats


# TASK 3: FIVE HYPOTHESIS TESTS

hypothesis_results = []

alpha = 0.05


# T1: One-sample t-test
# H0: Population mean resolution time = 24 hours

n = len(values)
mean = values.mean()
sample_std = values.std(ddof=1)

t1_stat = (mean - 24) / (sample_std / np.sqrt(n))
t1_df = n - 1
t1_p = 2 * stats.t.sf(abs(t1_stat), df=t1_df)

hypothesis_results.append({
    "test_id": "T1",
    "description": "One-sample t-test: mean resolution time equals 24 hours",
    "statistic": t1_stat,
    "df": t1_df,
    "p_value": t1_p,
    "decision": "reject_H0" if t1_p < alpha else "fail_to_reject_H0"
})


# T2: Independent two-sample t-test
# H0: Weekday and weekend mean resolution times are equal

closed["created_at"] = pd.to_datetime(closed["created_at"])

weekday = closed.loc[
    closed["created_at"].dt.day_of_week < 5,
    "resolution_hours"
]

weekend = closed.loc[
    closed["created_at"].dt.day_of_week >= 5,
    "resolution_hours"
]

n1 = len(weekday)
n2 = len(weekend)

mean1 = weekday.mean()
mean2 = weekend.mean()

s1_sq = weekday.var(ddof=1)
s2_sq = weekend.var(ddof=1)

t2_stat = (mean1 - mean2) / np.sqrt(
    s1_sq / n1 + s2_sq / n2
)

t2_df = n1 + n2 - 2
t2_p = 2 * stats.t.sf(abs(t2_stat), df=t2_df)

hypothesis_results.append({
    "test_id": "T2",
    "description": "Independent t-test: weekday versus weekend resolution time",
    "statistic": t2_stat,
    "df": t2_df,
    "p_value": t2_p,
    "decision": "reject_H0" if t2_p < alpha else "fail_to_reject_H0"
})


# T3: Paired t-test
# H0: Mean difference between before and after is zero

agents = pd.read_csv("data/agents.csv")

differences = agents["hours_before"] - agents["hours_after"]

n3 = len(differences)
difference_mean = differences.mean()
difference_std = differences.std(ddof=1)

t3_stat = difference_mean / (
    difference_std / np.sqrt(n3)
)

t3_df = n3 - 1
t3_p = 2 * stats.t.sf(abs(t3_stat), df=t3_df)

hypothesis_results.append({
    "test_id": "T3",
    "description": "Paired t-test: agent hours before versus after training",
    "statistic": t3_stat,
    "df": t3_df,
    "p_value": t3_p,
    "decision": "reject_H0" if t3_p < alpha else "fail_to_reject_H0"
})


# T4: One-way ANOVA
# H0: Four metro cities have equal mean resolution times

metro_cities = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]

city_groups = [
    closed.loc[
        closed["city"] == city,
        "resolution_hours"
    ]
    for city in metro_cities
]

f_stat, t4_p = stats.f_oneway(*city_groups)

t4_df = len(metro_cities) - 1

hypothesis_results.append({
    "test_id": "T4",
    "description": "One-way ANOVA: mean resolution time across four metro cities",
    "statistic": f_stat,
    "df": t4_df,
    "p_value": t4_p,
    "decision": "reject_H0" if t4_p < alpha else "fail_to_reject_H0"
})


# T5: Chi-square test of independence
# H0: Channel mix does not depend on city

metro_tickets = closed[
    closed["city"].isin(metro_cities)
]

contingency_table = pd.crosstab(
    metro_tickets["city"],
    metro_tickets["channel"]
)

chi2_stat, t5_p, t5_df, expected = stats.chi2_contingency(
    contingency_table
)

hypothesis_results.append({
    "test_id": "T5",
    "description": "Chi-square test: independence between city and channel",
    "statistic": chi2_stat,
    "df": t5_df,
    "p_value": t5_p,
    "decision": "reject_H0" if t5_p < alpha else "fail_to_reject_H0"
})


# Save all five tests
pd.DataFrame(hypothesis_results).to_csv(
    output_dir / "hypothesis_tests.csv",
    index=False
)

print("\nHypothesis test results:")
print(pd.DataFrame(hypothesis_results).to_string(index=False))

# Task 4: Confidence intervals and error rates

# 1. Confidence intervals for four metro cities

metro_cities = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]

ci_records = []

for city in metro_cities:
    city_values = closed.loc[
        closed["city"] == city, "resolution_hours"
    ]

    n = len(city_values)
    mean = city_values.mean()
    std = city_values.std(ddof=1)

    t_critical = stats.t.ppf(0.975, df=n - 1)
    margin = t_critical * std / np.sqrt(n)

    ci_records.append({
        "city": city,
        "n": n,
        "mean": mean,
        "ci_low": mean - margin,
        "ci_high": mean + margin
    })

pd.DataFrame(ci_records).to_csv(
    "outputs/confidence_intervals.csv", index=False
)


# 2. Simulated Type I error and power

population = values.to_numpy()
scenarios = [(24, 40), (28, 40), (24, 160), (28, 160)]

error_records = []

for true_mean, sample_size in scenarios:

    shifted_population = (
        population - population.mean() + true_mean
    )

    rng = np.random.default_rng(11)

    critical_value = stats.t.ppf(
        0.975, df=sample_size - 1
    )

    rejections = 0

    for _ in range(2000):
        sample = rng.choice(
            shifted_population,
            size=sample_size,
            replace=True
        )

        sample_mean = sample.mean()
        sample_std = sample.std(ddof=1)

        statistic = (
            sample_mean - 24
        ) / (sample_std / np.sqrt(sample_size))

        if abs(statistic) > critical_value:
            rejections += 1

    rejection_rate = rejections / 2000

    error_records.append({
        "true_mean": true_mean,
        "sample_size": sample_size,
        "rejection_rate": rejection_rate
    })

pd.DataFrame(error_records).to_csv(
    "outputs/error_rates.csv", index=False
)

print("Task 4 completed successfully.")