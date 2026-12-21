import streamlit as st
import pandas as pd
import numpy as np
from analysis_tools import example_data, numeric_columns, numeric_series, summary, relationship, compare_groups

st.set_page_config(page_title="Student Research & Survey Analysis Dashboard",
                   page_icon="📊", layout="wide")

st.title("Student Research & Survey Analysis Dashboard")
st.markdown("Explore your research data, discover patterns and learn how to interpret statistical evidence.")
with st.sidebar:
    st.header("Your dataset")
    source = st.radio("Choose a data source", ["Practice dataset", "Upload CSV"])
    if source == "Upload CSV":
        st.warning("Only upload anonymised, non-sensitive data. Files are processed on the app server.")
        file = st.file_uploader("CSV file (up to 10 MB)", type=["csv"])
        if file is None:
            st.info("Upload a CSV to begin, or select the practice dataset.")
            st.stop()
        if file.size > 10 * 1024 * 1024:
            st.error("This file is larger than 10 MB.")
            st.stop()
        try:
            df = pd.read_csv(file)
        except (ValueError, UnicodeError, pd.errors.ParserError) as e:
            st.error(f"Unable to read this CSV: {e}")
            st.stop()
        if df.empty or len(df.columns) == 0:
            st.error("The CSV must contain data and column headings.")
            st.stop()
        if len(df) > 50000 or len(df.columns) > 100:
            st.error("For this learning tool, use at most 50,000 rows and 100 columns.")
            st.stop()
    else:
        df = example_data()
        st.caption("180 simulated student survey responses; no real participants.")
        st.download_button("Download practice CSV", df.to_csv(index=False), "practice_survey.csv", "text/csv")
    st.divider()
    st.markdown("An educational project by [The Academic Papers UK](https://www.theacademicpapers.co.uk/).")

nums = numeric_columns(df)
a, b, c, d = st.columns(4)
a.metric("Observations", f"{len(df):,}")
b.metric("Variables", len(df.columns))
c.metric("Numeric variables", len(nums))
d.metric("Missing cells", f"{int(df.isna().sum().sum()):,}")

overview, describe, connections, groups, guide = st.tabs([
    "Data overview", "Descriptive statistics", "Relationships", "Group comparison", "Research guide"
])

with overview:
    st.subheader("Explore your dataset")
    st.dataframe(df.head(100), hide_index=True, use_container_width=True)
    st.caption("Preview of up to 100 observations.")
    st.subheader("Data quality")
    quality = pd.DataFrame({"Variable": df.columns, "Data type": df.dtypes.astype(str).values,
                            "Missing cells": df.isna().sum().values,
                            "Distinct non-missing": df.nunique().values})
    quality["Missing %"] = (100 * quality["Missing cells"] / len(df)).round(2)
    st.dataframe(quality, hide_index=True, use_container_width=True)
    st.caption(f"Exact duplicate rows: {df.duplicated().sum():,}. Review duplicates rather than automatically removing them.")
    st.download_button("Download data quality report", quality.to_csv(index=False), "data_quality.csv", "text/csv")

with describe:
    st.subheader("Summarise numeric variables")
    if not nums:
        st.info("This dataset has no numeric columns. Check your CSV formatting.")
    else:
        selected = st.multiselect("Variables to summarise", nums, default=nums[:4])
        if selected:
            result = summary(df, selected)
            st.dataframe(result.round(3), use_container_width=True)
            st.download_button("Download descriptive statistics", result.to_csv(), "descriptive_statistics.csv", "text/csv")
        else:
            st.info("Select at least one variable.")
        var = st.selectbox("Variable to visualise", nums)
        values = numeric_series(df, var).dropna()
        if not values.empty:
            bins = st.slider("Histogram bins", 5, 40, 12)
            counts, edges = np.histogram(values, bins=bins)
            chart = pd.DataFrame({"Interval start": edges[:-1], "Frequency": counts})
            st.bar_chart(chart, x="Interval start", y="Frequency")
            st.caption("Each bar counts observations in its equal-width interval. The last bin includes its upper endpoint.")
            st.markdown(f"**Median:** {values.median():.2f}  ·  **Valid observations:** {len(values):,}")
        else:
            st.info("No finite values to plot.")
    st.caption("Standard deviation uses the sample formula. Missing or infinite values are excluded per variable.")

with connections:
    st.subheader("Correlation and simple linear regression")
    if len(nums) < 2:
        st.info("At least two numeric variables are needed.")
    else:
        x = st.selectbox("Explanatory variable (X)", nums)
        y = st.selectbox("Outcome variable (Y)", [v for v in nums if v != x])
        method = st.radio("Correlation method", ["Pearson", "Spearman"], horizontal=True)
        try:
            pair, result = relationship(df, x, y, method)
            m1, m2, m3 = st.columns(3)
            m1.metric(f"{method} correlation", f"{result['Correlation']:.3f}")
            m2.metric("p-value", f"{result['Correlation p-value']:.3g}")
            m3.metric("Linear model R²", f"{result['R-squared']:.3f}")
            st.scatter_chart(pair.rename(columns={"x": x, "y": y}), x=x, y=y)
            line_x = np.linspace(pair.x.min(), pair.x.max(), 50)
            st.line_chart(pd.DataFrame({x: line_x, "Predicted outcome": result["Intercept"]+result["Slope"]*line_x}),
                          x=x, y="Predicted outcome")
            st.caption("Fitted linear model (shown separately from observed data).")
            st.write(f"Complete pairs: {result['Complete pairs']:,}. Estimated outcome change per unit of X: {result['Slope']:.3f}.")
            st.download_button("Download relationship results", pd.DataFrame([result]).assign(method=method, x=x, y=y).to_csv(index=False),
                               "relationship_results.csv", "text/csv")
        except ValueError as e:
            st.warning(str(e))
        st.info("Pearson measures linear association; Spearman measures rank-based monotonic association. The regression is ordinary least squares regardless of the chosen correlation method. Association is not evidence of causation.")

with groups:
    st.subheader("Compare two independent groups")
    categorical = [col for col in df.columns if 2 <= df[col].nunique() <= 30]
    if not nums or not categorical:
        st.info("A numeric outcome and a grouping variable with 2–30 distinct values are needed.")
    else:
        outcome = st.selectbox("Numeric outcome", nums, key="group_outcome")
        candidates = [col for col in categorical if col != outcome]
        if not candidates:
            st.info("Select a different outcome or upload a separate grouping variable.")
        else:
            group = st.selectbox("Grouping variable", candidates)
            levels = df[group].dropna().unique().tolist()
            first = st.selectbox("First group", levels, format_func=str)
            second = st.selectbox("Second group", [v for v in levels if v != first], format_func=str)
            try:
                table, results = compare_groups(df, outcome, group, first, second)
                st.dataframe(table.round(3), hide_index=True, use_container_width=True)
                st.bar_chart(table, x="Group", y="Mean")
                left, right = st.columns(2)
                left.metric("Mean difference", f"{results['Mean difference (first − second)']:.3f}")
                right.metric("Welch test p-value", f"{results['p-value']:.3g}")
                st.write(f"95% confidence interval: {results['95% CI lower']:.3f} to {results['95% CI upper']:.3f}")
                st.download_button("Download group comparison", pd.DataFrame([results]).assign(
                    grouping=group, outcome=outcome, first=str(first), second=str(second)).to_csv(index=False),
                    "group_comparison.csv", "text/csv")
            except ValueError as e:
                st.warning(str(e))
    st.info("Welch's independent-samples t-test does not require equal variances. It assumes independent observations; small samples may be sensitive to non-normal distributions and outliers. It is not appropriate for paired or repeated measures.")

with guide:
    st.subheader("From research question to results")
    st.markdown("""
1. **Define your question.** Identify your outcome and variables before examining results.
2. **Check data quality.** Investigate missingness, duplicates, unusual observations and measurement errors.
3. **Choose a method.** Summarise distributions, examine relationships or compare independent groups.
4. **Assess assumptions.** Consider independence, sample selection, distribution shape and outliers.
5. **Interpret carefully.** Report sample sizes, effect estimates and uncertainty. A small p-value does not establish practical importance or causality.

### Further educational resources

For additional resources on dissertation planning, academic research methodology and presenting findings, visit [The Academic Papers UK](https://www.theacademicpapers.co.uk/), the publisher of this educational project.

### Responsible use

The practice dataset is entirely synthetic. Do not report it as real empirical research. These exploratory results are not a substitute for a justified research design, ethics approval where required, or independent interpretation. Upload only data you are authorised to use. Multiple exploratory tests increase the risk of false positives.
""")
    st.caption("This app does not write uploaded CSV files to disk or cache datasets. The hosting service still processes requests; do not upload confidential or personal information.")
