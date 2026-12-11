"""Part C, Tasks 1-4: Descriptive statistics, outlier flags, sampling/CLT, hypothesis tests, CIs and error rates."""
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

METROS = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def main():
    os.makedirs("outputs", exist_ok=True)
    tickets = pd.read_csv("data/clean/tickets.csv")
    closed = tickets.dropna(subset=["resolution_hours"]).copy()
    vals = closed["resolution_hours"].to_numpy(dtype=float)
    s = closed["resolution_hours"]

    # 1. Descriptives & Outliers
    n = len(vals)
    mean_val = float(np.mean(vals))
    median_val = float(np.median(vals))
    std_sample = float(np.std(vals, ddof=1))
    std_pop = float(np.std(vals, ddof=0))
    skew_pop = float(s.skew())
    q1 = float(s.quantile(0.25))
    q3 = float(s.quantile(0.75))
    iqr = q3 - q1

    desc_rows = [
        ("n", n),
        ("mean", round(mean_val, 4)),
        ("median", round(median_val, 4)),
        ("std_sample", round(std_sample, 4)),
        ("std_population", round(std_pop, 4)),
        ("skew", round(skew_pop, 4)),
        ("q1", round(q1, 4)),
        ("q3", round(q3, 4)),
    ]
    pd.DataFrame(desc_rows, columns=["metric", "value"]).to_csv("outputs/descriptives.csv", index=False)

    z_scores = np.abs((vals - mean_val) / std_pop)
    outlier_rows = [
        {"method": "IQR", "parameter": 1.0, "count": int(np.sum(vals > q3 + 1.0 * iqr))},
        {"method": "IQR", "parameter": 1.5, "count": int(np.sum(vals > q3 + 1.5 * iqr))},
        {"method": "IQR", "parameter": 3.0, "count": int(np.sum(vals > q3 + 3.0 * iqr))},
        {"method": "z-score", "parameter": 3, "count": int(np.sum(z_scores > 3.0))},
    ]
    pd.DataFrame(outlier_rows).to_csv("outputs/outliers.csv", index=False)

    # 2. Sampling & CLT
    all_cities = sorted(closed["city"].unique())
    pop_shares = closed["city"].value_counts(normalize=True).reindex(all_cities, fill_value=0.0)

    srs = closed.sample(400, random_state=7)
    stratified = closed.groupby("city", group_keys=False).sample(frac=400 / len(closed), random_state=7)
    convenience = closed.sort_values(["city", "ticket_id"]).head(400)

    sampling_rows = []
    for method, samp in [("srs", srs), ("stratified", stratified), ("convenience", convenience)]:
        m_err = float(abs(samp["resolution_hours"].mean() - mean_val))
        s_shares = samp["city"].value_counts(normalize=True).reindex(all_cities, fill_value=0.0)
        tvd = float(0.5 * np.abs(s_shares - pop_shares).sum())
        sampling_rows.append({
            "method": method,
            "n": int(len(samp)),
            "mean_error": round(m_err, 6),
            "city_tvd": round(tvd, 6),
        })
    pd.DataFrame(sampling_rows).to_csv("outputs/sampling.csv", index=False)

    rng_clt = np.random.default_rng(42)
    sample_means = np.array([rng_clt.choice(vals, size=50, replace=True).mean() for _ in range(500)])
    emp_sd = float(np.std(sample_means, ddof=1))
    theo_se = float(std_pop / np.sqrt(50))
    clt_data = {
        "empirical_sd_of_means": round(emp_sd, 4),
        "theoretical_se": round(theo_se, 4),
        "ratio": round(emp_sd / theo_se, 4),
        "skew_of_means": round(float(pd.Series(sample_means).skew()), 4),
        "skew_of_population": round(skew_pop, 4),
    }
    with open("outputs/clt.json", "w", encoding="utf-8") as f:
        json.dump(clt_data, f, indent=2)

    # 3. Five hypothesis tests at alpha = 0.05
    alpha = 0.05
    tests_out = []

    # T1: one-sample mean = 24
    df_t1 = n - 1
    t1_stat = float((mean_val - 24.0) / (std_sample / np.sqrt(n)))
    t1_p = float(2.0 * stats.t.sf(abs(t1_stat), df_t1))
    tests_out.append({
        "test_id": "T1",
        "description": "One-sample t-test: H0 mean resolution_hours == 24 (closed tickets)",
        "statistic": round(t1_stat, 4),
        "df": df_t1,
        "p_value": t1_p,
        "decision": "reject_H0" if t1_p < alpha else "fail_to_reject_H0",
    })

    # T2: weekday vs weekend
    is_weekday = pd.to_datetime(closed["created_at"]).dt.day_of_week < 5
    x_wk = closed.loc[is_weekday, "resolution_hours"].to_numpy(dtype=float)
    x_we = closed.loc[~is_weekday, "resolution_hours"].to_numpy(dtype=float)
    df_t2 = len(x_wk) + len(x_we) - 2
    t2_stat = float((x_wk.mean() - x_we.mean()) / np.sqrt(x_wk.var(ddof=1) / len(x_wk) + x_we.var(ddof=1) / len(x_we)))
    t2_p = float(2.0 * stats.t.sf(abs(t2_stat), df_t2))
    tests_out.append({
        "test_id": "T2",
        "description": "Two-sample t-test: weekday vs weekend closed ticket resolution_hours",
        "statistic": round(t2_stat, 4),
        "df": df_t2,
        "p_value": t2_p,
        "decision": "reject_H0" if t2_p < alpha else "fail_to_reject_H0",
    })

    # T3: paired agents before vs after
    agents = pd.read_csv("data/agents.csv")
    diffs = (agents["hours_before"] - agents["hours_after"]).to_numpy(dtype=float)
    df_t3 = len(diffs) - 1
    t3_stat = float(diffs.mean() / (diffs.std(ddof=1) / np.sqrt(len(diffs))))
    t3_p = float(2.0 * stats.t.sf(abs(t3_stat), df_t3))
    tests_out.append({
        "test_id": "T3",
        "description": "Paired t-test: agent hours_before - hours_after == 0",
        "statistic": round(t3_stat, 4),
        "df": df_t3,
        "p_value": t3_p,
        "decision": "reject_H0" if t3_p < alpha else "fail_to_reject_H0",
    })

    # T4: one-way ANOVA across four metro cities
    metro_groups = [closed.loc[closed["city"] == c, "resolution_hours"].to_numpy(dtype=float) for c in METROS]
    f_stat, t4_p = stats.f_oneway(*metro_groups)
    tests_out.append({
        "test_id": "T4",
        "description": "One-way ANOVA: equal mean resolution_hours across 4 metro cities",
        "statistic": round(float(f_stat), 4),
        "df": len(METROS) - 1,
        "p_value": float(t4_p),
        "decision": "reject_H0" if t4_p < alpha else "fail_to_reject_H0",
    })

    # T5: chi-square independence of metro city and channel
    closed_metros = closed[closed["city"].isin(METROS)]
    ct = pd.crosstab(closed_metros["city"], closed_metros["channel"])
    chi2, t5_p, chi_df, _ = stats.chi2_contingency(ct)
    tests_out.append({
        "test_id": "T5",
        "description": "Chi-square test: channel mix independence across 4 metro cities",
        "statistic": round(float(chi2), 4),
        "df": int(chi_df),
        "p_value": float(t5_p),
        "decision": "reject_H0" if t5_p < alpha else "fail_to_reject_H0",
    })

    pd.DataFrame(tests_out).to_csv("outputs/hypothesis_tests.csv", index=False)

    # 4. 95% confidence intervals for 4 metro cities
    ci_rows = []
    for city in METROS:
        g = closed.loc[closed["city"] == city, "resolution_hours"].to_numpy(dtype=float)
        gn = len(g)
        gm = float(np.mean(g))
        gse = float(np.std(g, ddof=1) / np.sqrt(gn))
        t_crit = float(stats.t.ppf(0.975, gn - 1))
        ci_rows.append({
            "city": city,
            "n": gn,
            "mean": round(gm, 4),
            "ci_low": round(gm - t_crit * gse, 4),
            "ci_high": round(gm + t_crit * gse, 4),
        })
    pd.DataFrame(ci_rows).to_csv("outputs/confidence_intervals.csv", index=False)

    # Error rates simulation
    err_rows = []
    for true_mean, sample_size in [(24, 40), (28, 40), (24, 160), (28, 160)]:
        pop = vals - mean_val + true_mean
        rng_sim = np.random.default_rng(11)
        t_crit = float(stats.t.ppf(0.975, sample_size - 1))
        rejects = 0
        for _ in range(2000):
            samp = rng_sim.choice(pop, size=sample_size, replace=True)
            t_stat = (samp.mean() - 24.0) / (samp.std(ddof=1) / np.sqrt(sample_size))
            if abs(t_stat) > t_crit:
                rejects += 1
        err_rows.append({
            "true_mean": true_mean,
            "sample_size": sample_size,
            "rejection_rate": round(rejects / 2000.0, 4),
        })
    pd.DataFrame(err_rows).to_csv("outputs/error_rates.csv", index=False)
    print("Part C stats completed.")


if __name__ == "__main__":
    main()
