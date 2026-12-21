"""Educational statistics helpers, independent of the web interface."""
import numpy as np
import pandas as pd
from scipy import stats


def example_data(n=180):
    rng = np.random.default_rng(42)
    study = rng.choice(["Individual study", "Study group"], n)
    hours = rng.uniform(2, 25, n)
    sleep = rng.normal(7, 0.8, n).clip(4, 10)
    score = (40 + 1.5 * hours + 1.8 * sleep + rng.normal(0, 9, n)).clip(0, 100)
    stress = (7 - 0.35 * sleep + rng.normal(0, 1.2, n)).clip(1, 10)
    return pd.DataFrame({
        "Study method": study, "Weekly study hours": hours.round(1),
        "Average sleep hours": sleep.round(1), "Assessment score": score.round(1),
        "Self-reported stress": stress.round(1),
        "Year of study": rng.choice(["Year 1", "Year 2", "Year 3"], n)
    })


def numeric_columns(df):
    return [c for c in df.select_dtypes(include="number").columns
            if not pd.api.types.is_complex_dtype(df[c])]


def numeric_series(df, col):
    return pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)


def summary(df, cols):
    cleaned = pd.DataFrame({c: numeric_series(df, c) for c in cols})
    output = cleaned.describe().T
    output["median"] = cleaned.median()
    output["missing / nonfinite"] = cleaned.isna().sum()
    return output


def relationship(df, x, y, method="Pearson"):
    pair = pd.DataFrame({"x": numeric_series(df, x), "y": numeric_series(df, y)}).dropna()
    if len(pair) < 3 or pair.x.nunique() < 2 or pair.y.nunique() < 2:
        raise ValueError("Choose two varying numeric variables with at least three complete pairs.")
    if method not in {"Pearson", "Spearman"}:
        raise ValueError("Unknown correlation method.")
    corr = stats.pearsonr(pair.x, pair.y) if method == "Pearson" else stats.spearmanr(pair.x, pair.y)
    fit = stats.linregress(pair.x, pair.y)
    return pair, {"Complete pairs": len(pair), "Correlation": float(corr.statistic),
                  "Correlation p-value": float(corr.pvalue),
                  "Slope": float(fit.slope), "Intercept": float(fit.intercept),
                  "R-squared": float(fit.rvalue ** 2)}


def compare_groups(df, outcome, group, first, second):
    vals = numeric_series(df, outcome)
    a = vals[df[group] == first].dropna()
    b = vals[df[group] == second].dropna()
    if len(a) < 2 or len(b) < 2 or (a.var() == 0 and b.var() == 0):
        raise ValueError("Both groups need at least two valid observations and some variation.")
    test = stats.ttest_ind(a, b, equal_var=False)
    se = np.sqrt(a.var() / len(a) + b.var() / len(b))
    va, vb = a.var()/len(a), b.var()/len(b)
    dof = (va + vb)**2 / (va**2/(len(a)-1) + vb**2/(len(b)-1))
    diff = float(a.mean() - b.mean())
    margin = float(stats.t.ppf(.975, dof) * se)
    table = pd.DataFrame({"Group": [str(first), str(second)], "N": [len(a), len(b)],
                          "Mean": [a.mean(), b.mean()], "SD": [a.std(), b.std()]})
    results = {"Welch t": float(test.statistic), "p-value": float(test.pvalue),
               "Mean difference (first − second)": diff,
               "95% CI lower": diff-margin, "95% CI upper": diff+margin}
    return table, results
