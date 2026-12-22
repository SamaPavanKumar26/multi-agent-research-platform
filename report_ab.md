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

## 2. Literature Review (arXiv API)
- **Search Query:** `(ti:"A/B testing" OR abs:"A/B testing") AND (ti:online OR abs:online) AND (ti:revenue OR abs:revenue)` (cached: False)
- **Status:** `ok` — Retrieved 5 paper(s) from arXiv. All papers are labelled 'possibly related' (relevance not verified) and are not claimed to support the findings.
- **Papers Retrieved:** 5

> **Disclaimer:** Papers below were retrieved automatically from arXiv and are labelled **possibly related** (relevance not verified). They are **not** claimed to support the statistical findings.

### 1. [possibly related] Offline A/B testing for Recommender Systems
- **Authors:** Alexandre Gilotte, Clément Calauzènes, Thomas Nedelec, Alexandre Abraham, Simon Dollé
- **Year:** 2018 | **URL:** http://arxiv.org/abs/1801.07030v1
- **Abstract:** Before A/B testing online a new version of a recommender system, it is usual to perform some offline evaluations on historical data. We focus on evaluation methods that compute an estimator of the potential uplift in revenue that could generate this new technology. It helps to iterate faster and to avoid losing money by detecting poor policies. These estimators are known as counterfactual or off-policy estimators. We show that traditional counterfactual estimators such as capped importance sampling and normalised importance sampling are experimentally not having satisfying bias-variance compromises in the context of personalised product recommendation for online advertising. We propose two variants of counterfactual estimates with different modelling of the bias that prove to be accurate in real-world conditions. We provide a benchmark of these estimators by showing their correlation with business metrics observed by running online A/B tests on a commercial recommender system.

### 2. [possibly related] Fast and Feasible: Permutation-based Constrained Reranking for Revenue Maximization
- **Authors:** Svetlana Shirokovskikh, Anastasiia Soboleva, Ekaterina Solodneva, Aleksandr Katrutsa, Roman Loginov, Egor Samosvat
- **Year:** 2026 | **URL:** http://arxiv.org/abs/2606.28059v1
- **Abstract:** Search and recommender systems have produced highly relevant search results. A natural next step in the development of such systems in e-commerce is to rerank these results to increase the platform's revenue from paid promotion products. However, maximizing revenue alone may degrade the user experience by reducing relevance or increasing fraud risk. To avoid this, we state the reranking problem as an integer linear program ($ILP$) that maximizes revenue subject to per-query constraints on other metrics, e.g., relevance. Since solving $ILP$ exactly for every query is slow for deployment to the online service, we propose a lightweight permutation-based reranking approximation algorithm PermR. At each step, the algorithm selects a pair of neighboring items and swaps them to either improve the objective or repair a violated constraint. We evaluate PermR across multiple categories of a large classified platform in offline and online settings. PermR achieves about 63\% of the ILP revenue improvement, within production latency limits, preserving all constraints. In a 14-day online A/B test over 56 million search queries, PermR increased revenue by $2$\%.

### 3. [possibly related] A More Accurate Algorithm Comparison through A/B Testing using Offline Evaluation Methods
- **Authors:** Koki Konishi, Masataka Ushiku, Yuta Saito
- **Year:** 2026 | **URL:** http://arxiv.org/abs/2607.01958v2
- **Abstract:** A/B testing is the gold standard for selecting the better algorithm in online services. While offline evaluation has attracted attention as a safer alternative due to the high experimental costs and the potential risk of degrading user experience and revenue in A/B testing, it is widely recognized that the estimation accuracy of offline evaluation is substantially lower. As a result, final selection decisions are typically made through A/B testing. Contrary to this conventional view, we reveal a counterintuitive phenomenon in which A/B testing can produce a higher algorithm selection error rate than offline evaluation. This occurs because the sample mean estimator used in A/B testing does not induce positive correlation, which is crucial for reducing critical selection errors, namely underestimating the truly superior algorithm and overestimating the truly inferior one. In contrast, offline evaluation methods unintentionally generate this beneficial correlation by relying on shared offline data when estimating and comparing the performance of multiple algorithms. Building on this insight, we propose an estimator that intentionally induces positive correlation to improve algorithm selection in A/B testing. The key idea is to introduce a hypothetical middle algorithm and to estimate the performance difference between algorithms A, M, and B in a stepwise manner using shared data at each step. This approach enables the application of offline evaluation techniques in each step, thereby inducing positive correlation and reducing critical selection errors. Furthermore, we derive the optimal middle algorithm regarding the resulting variance and analyze its advantages over existing methods through bias-variance analysis. Experiments on real-world data demonstrate that our estimator achieves the same selection error rate as existing approaches while using only one half of the A/B testing data.

### 4. [possibly related] Boosting Retailer Revenue by Generated Optimized Combined Multiple Digital Marketing Campaigns
- **Authors:** Yafei Xu, Tian Xie, Yu Zhang
- **Year:** 2020 | **URL:** http://arxiv.org/abs/2009.08949v1
- **Abstract:** Campaign is a frequently employed instrument in lifting up the GMV (Gross Merchandise Volume) of retailer in traditional marketing. As its counterpart in online context, digital-marketing-campaign (DMC) has being trending in recent years with the rapid development of the e-commerce. However, how to empower massive sellers on the online retailing platform the capacity of applying combined multiple digital marketing campaigns to boost their shops' revenue, is still a novel topic. In this work, a comprehensive solution of generating optimized combined multiple DMCs is presented. Firstly, a potential personalized DMC pool is generated for every retailer by a newly proposed neural network model, i.e. the DMCNet (Digital-Marketing-Campaign Net). Secondly, based on the sub-modular optimization theory and the DMC pool by DMCNet, the generated combined multiple DMCs are ranked with respect to their revenue generation strength then the top three ranked campaigns are returned to the sellers' back-end management system, so that retailers can set combined multiple DMCs for their online shops just in one-shot. Real online A/B-test shows that with the integrated solution, sellers of the online retailing platform increase their shops' GMVs with approximately 6$\%$.

### 5. [possibly related] Powerful A/B-Testing Metrics and Where to Find Them
- **Authors:** Olivier Jeunen, Shubham Baweja, Neeti Pokharna, Aleksei Ustimenko
- **Year:** 2024 | **URL:** http://arxiv.org/abs/2407.20665v1
- **Abstract:** Online controlled experiments, colloquially known as A/B-tests, are the bread and butter of real-world recommender system evaluation. Typically, end-users are randomly assigned some system variant, and a plethora of metrics are then tracked, collected, and aggregated throughout the experiment. A North Star metric (e.g. long-term growth or revenue) is used to assess which system variant should be deemed superior. As a result, most collected metrics are supporting in nature, and serve to either (i) provide an understanding of how the experiment impacts user experience, or (ii) allow for confident decision-making when the North Star metric moves insignificantly (i.e. a false negative or type-II error). The latter is not straightforward: suppose a treatment variant leads to fewer but longer sessions, with more views but fewer engagements; should this be considered a positive or negative outcome? The question then becomes: how do we assess a supporting metric's utility when it comes to decision-making using A/B-testing? Online platforms typically run dozens of experiments at any given time. This provides a wealth of information about interventions and treatment effects that can be used to evaluate metrics' utility for online evaluation. We propose to collect this information and leverage it to quantify type-I, type-II, and type-III errors for the metrics of interest, alongside a distribution of measurements of their statistical power (e.g. $z$-scores and $p$-values). We present results and insights from building this pipeline at scale for two large-scale short-video platforms: ShareChat and Moj; leveraging hundreds of past experiments to find online metrics with high statistical power.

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
