# IFN647 - Assignment 2 - Group 10
# Members:
#   - Nam Phong Le     (n12122882)
#   - Khang Vo         (n12043052)
#   - Nhu Hieu Nguyen  (n12194778)
#
# Task 5 - Significance Testing
#
# Paired Student's t-test comparing Model_C against each baseline on each
# of the three effectiveness measures (per-topic results loaded from the
# Tables produced by task4). H0: mean of paired differences is zero.
#
# A positive t means Model_C scored higher on average; p < 0.05 rejects H0.
#
# Implementation note: the two-sided p-value is computed with numpy only.
# The regularized incomplete beta function I_x(a, b) is evaluated via a
# continued-fraction expansion (Numerical Recipes, Press et al.), so no
# scipy import is required.

import math
import numpy as np
import pandas as pd

RESULTS_DIR = "."


# Continued-fraction evaluation of I_x(a, b). Used for the two-sided
# Student-t p-value:  p = I_{ df / (df + t^2) } (df/2, 1/2).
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
        if abs(d) < 1.0e-30: d = 1.0e-30
        c = 1.0 + aa / c
        if abs(c) < 1.0e-30: c = 1.0e-30
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < 1.0e-30: d = 1.0e-30
        c = 1.0 + aa / c
        if abs(c) < 1.0e-30: c = 1.0e-30
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            return h
    return h

def betai(a, b, x):
    if x <= 0.0 or x >= 1.0:
        return float(x)
    log_bt = (math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
              + a * math.log(x) + b * math.log(1.0 - x))
    bt = math.exp(log_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    else:
        return 1.0 - bt * _betacf(b, a, 1.0 - x) / b

def t_two_sided_pvalue(t, df):
    x = df / (df + t * t)
    return betai(0.5 * df, 0.5, x)


# Paired t-test on two arrays of equal length.
def paired_ttest(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    d = a - b
    n = len(d)
    if n < 2:
        return 0.0, 1.0
    mean = d.mean()
    sd   = d.std(ddof=1)
    if sd == 0.0:
        return 0.0, 1.0
    t = mean / (sd / math.sqrt(n))
    p = t_two_sided_pvalue(t, n - 1)
    return t, p


# Load a metric table (Table1/2/3) and return per-topic vectors for each
# model. The trailing MAP / Average summary row is stripped.
def load_metric_table(path):
    df = pd.read_csv(path, index_col=0)
    df = df[~df.index.isin(["MAP", "Average"])]
    return {col: df[col].values for col in df.columns}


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
            t, p = paired_ttest(model_c_vec, vectors[baseline])
            rows.append({
                "metric":              metric_name,
                "model_a":             "ModelC",
                "model_b":             baseline,
                "t_stat":              round(t, 4),
                "p_value":             round(p, 4),
                "significant_at_0.05": p < 0.05,
            })

    out = pd.DataFrame(rows)
    out.to_csv(RESULTS_DIR + "/tTestResults.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
