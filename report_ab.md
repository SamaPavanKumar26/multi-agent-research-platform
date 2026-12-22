# Multi-Agent Research Report

**Research Question:** Does variant B increase revenue_usd?
**Dataset:** `data/ab_conversion.csv`
**Critic Approved:** True (Retries used: 0/2)

## Direct Answer
**B had higher mean revenue_usd than A (46.42 vs 29.98)** (difference (B minus A) = 16.43, 95% CI [11.46, 21.40], Cohen's d (B minus A) = 1.7098, Holm-adjusted p < 0.0001; **exploratory**). This indicates a causal effect only if units were randomly assigned to groups.

## Executive Summary
Completed 3 valid exploratory test(s) out of 3 total recorded test(s); 3 remained significant after Holm-Bonferroni correction (alpha = 0.05).

## 1. Research Plan (Research Lead)
- **Objective:** Investigate: Does variant B increase revenue_usd?

## 2. Literature Review (Placeholder)
> **[PLACEHOLDER]** PLACEHOLDER: Literature search is not connected in Step 1. No external papers were queried and no citations were generated.
- **Citations count:** 0

## 3. Dataset Profile (Data Agent)
- **Rows:** 60 | **Columns:** 7
- **Numeric Columns:** page_load_ms, scroll_depth_pct, revenue_usd
- **Categorical Columns:** variant, region, converted
- **ID Columns Excluded from Analysis:** session_id

## 4. Exploratory Statistical Experiment Results (pandas / SciPy / statsmodels)
> **Note:** All findings below are **exploratory** and include **Holm-Bonferroni** adjusted p-values across all tests executed across all attempts.

### Primary Hypothesis (Answers Research Question)

### H1 (Primary — Answers Research Question, Attempt 0, Exploratory): Mean revenue_usd differs between variant groups.
- **Primary Test:** `Welch's t-test` (`two_group`) | **Status:** `ok` | **Classification:** `exploratory`
- **Sample Size (n):** 60 (dropped 0 incomplete row(s))
- **Test Statistic & p-value:** t = -6.6219, raw p < 0.0001, Holm-adjusted p < 0.0001
- **Effect Size (Cohen's d, B minus A):** 1.7098
- **95% CI for Mean Difference (B minus A):** 16.43 [11.46, 21.40]
  - Group `A`: n = 30, mean = 29.98, sd = 9.68
  - Group `B`: n = 30, mean = 46.42, sd = 9.54

### Secondary Hypotheses (Exploratory)

### H2 (Secondary, Attempt 0, Exploratory): scroll_depth_pct is linearly correlated with revenue_usd.
- **Primary Test:** `Pearson correlation` (`correlation`) | **Status:** `ok` | **Classification:** `exploratory`
- **Sample Size (n):** 60 (dropped 0 incomplete row(s))
- **Test Statistic & p-value:** r = 0.8052, raw p < 0.0001, Holm-adjusted p < 0.0001
- **Effect Size (Pearson r):** 0.8052

### H3 (Secondary, Attempt 0, Exploratory): Linear combination of page_load_ms, scroll_depth_pct explains variance in revenue_usd.
- **Primary Test:** `OLS Linear Regression (F-test)` (`ols_regression`) | **Status:** `ok` | **Classification:** `exploratory`
- **Sample Size (n):** 60 (dropped 0 incomplete row(s))
- **Test Statistic & p-value:** F = 61.0412, raw p < 0.0001, Holm-adjusted p < 0.0001
- **Effect Size (R-squared):** 0.6817
- **Adjusted R^2:** 0.6705
  - `const`: beta = 18.2378, SE = 7.2125, p = 0.0142
  - `page_load_ms`: beta = -0.0120, SE = 0.0049, p = 0.0175
  - `scroll_depth_pct`: beta = 0.5234, SE = 0.0575, p < 0.0001

## 5. Critic Review
- **Approved:** True
- **Feedback:** Methodology verified across 3 recorded test(s). All column references, primary test selections, and effect sizes are valid.

## 6. Execution Trace
`research_lead -> literature -> data -> hypothesis -> experiment -> critic -> report`
