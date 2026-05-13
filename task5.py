# Task 5. Significance Testing
# Conduct a statistical significance test to compare Model_C with the two
# baseline models, and determine whether Model_C outperforms the baselines.
# A paired (one-sample on the differences) Student's t-test is used,
# applied to the per-topic effectiveness scores produced by task4.
# Specifically, perform pairwise comparisons between:
#   - Baseline1 and Model_C
#   - Baseline2 and Model_C
#
# Report the results of the t-test, including both the p-value and the
# t-statistic. The test is conducted using three effectiveness measures
# (AP, P@10, DCG@10); using multiple measures generally provides stronger
# evidence against the null hypothesis. A common significance threshold
# is a p-value of 0.05.
#
# Implementation note: the t-statistic is computed with numpy only.
# The two-sided p-value of Student's t distribution is computed via the
# regularized incomplete beta function I_x(a, b) evaluated by a continued-
# fraction expansion. No scipy dependency.

import math
import pandas as pd
import numpy as np

# === PARAMETERS ===========================================================
RESULTS_DIR = "."

# Regularized incomplete beta function I_x(a, b) via continued fraction.
# Adapted from Numerical Recipes (Press et al.). Used to evaluate the
# Student t two-sided p-value:
#     p = I_{ df / (df + t^2) } (df / 2, 1 / 2)

def _betacf(a, b, x, max_iter=200, eps=3.0e-7):
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < 1.0e-30:
        d = 1.0e-30
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < 1.0e-30:
            d = 1.0e-30
        c = 1.0 + aa / c
        if abs(c) < 1.0e-30:
            c = 1.0e-30
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < 1.0e-30:
            d = 1.0e-30
        c = 1.0 + aa / c
        if abs(c) < 1.0e-30:
            c = 1.0e-30
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            return h
    return h

def betai(a, b, x):
    if x < 0.0 or x > 1.0:
        return float("nan")
    if x == 0.0 or x == 1.0:
        return x
    log_bt = (math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
              + a * math.log(x) + b * math.log(1.0 - x))
    bt = math.exp(log_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    else:
        return 1.0 - bt * _betacf(b, a, 1.0 - x) / b

def t_two_sided_pvalue(t, df):
    # two-sided p-value for Student's t distribution with df degrees of freedom
    x = df / (df + t * t)
    return betai(0.5 * df, 0.5, x)

# Paired t-test on two arrays of equal length.
# Returns (t_statistic, two_sided_p_value). Null hypothesis: mean of the
# paired differences is zero. n must be >= 2.

def paired_ttest(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    d = a - b
    n = len(d)
    if n < 2:
        return 0.0, 1.0
    mean = d.mean()
    sd   = d.std(ddof=1)
    # print(mean, sd, n)
    if sd == 0.0:
        return 0.0, 1.0
    t = mean / (sd / math.sqrt(n))
    p = t_two_sided_pvalue(t, n - 1)
    return t, p

# Load a metric table (Table1/2/3) and return per-topic numpy vectors for
# each model column. Strips the trailing MAP/Average summary row.

def load_metric_table(path):
    df = pd.read_csv(path, index_col=0)
    # drop summary row whatever its label
    df = df[~df.index.isin(["MAP", "Average"])]
    # print(df.head())
    return {col: df[col].values for col in df.columns}

# Main
# For each effectiveness measure run two paired t-tests:
#   1. ModelC vs Baseline1
#   2. ModelC vs Baseline2
# A positive t means ModelC scored higher on average; a p-value below 0.05
# rejects the null hypothesis of equal performance.

def main():
    metrics = [
        ("AP",     RESULTS_DIR + "/Table1_AveragePrecision.csv"),
        ("P@10",   RESULTS_DIR + "/Table2_PrecisionAt10.csv"),
        ("DCG@10", RESULTS_DIR + "/Table3_DCG10.csv"),
    ]

    rows = []
    for metric_name, path in metrics:
        vectors = load_metric_table(path)
        model_c_vec = vectors["ModelC"]

        for baseline in ("Baseline1", "Baseline2"):
            base_vec = vectors[baseline]
            t, p = paired_ttest(model_c_vec, base_vec)
            rows.append({
                "metric":               metric_name,
                "model_a":              "ModelC",
                "model_b":              baseline,
                "t_stat":               round(t, 4),
                "p_value":              round(p, 4),
                "significant_at_0.05":  p < 0.05,
            })

    out = pd.DataFrame(rows)
    out.to_csv(RESULTS_DIR + "/tTestResults.csv", index=False)
    print(out.to_string(index=False))

if __name__ == "__main__":
    main()
