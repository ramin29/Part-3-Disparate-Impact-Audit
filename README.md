# COMPAS Fairness Audit

Analysis of the COMPAS recidivism risk prediction algorithm using machine learning, explainability methods, and disparate impact metrics.

## Purpose of the Analysis

This project conducts a comprehensive fairness audit of the COMPAS (Correctional Offender Management Profiling for Alternative Sanctions) algorithm used in the U.S. criminal justice system to predict recidivism risk.

The analysis addresses three main objectives:

1. Model Replication: Translate the ProPublica COMPAS analysis from R to Python, including exploratory data analysis, logistic regression modeling, and evaluation of racial disparities in false positive and false negative rates.

2. Explainability Analysis: Apply SHAP, LIME, and DiCE methods to understand model behavior, compare feature attributions, and generate counterfactual explanations for individual predictions.

3. Disparate Impact Audit: Compute industry-standard fairness metrics (AIR, ME, SMD) for race and sex, conduct intersectional analysis, and test statistical significance of error rate disparities.

Key Research Questions:
- Does the COMPAS algorithm exhibit differential error rates across racial groups?
- What features drive risk score predictions according to multiple explanation methods?
- Do SHAP and LIME agree on feature importance? Where do they diverge?
- Which intersectional subgroups face the greatest adverse impact?
- Are observed disparities statistically significant?


## Project Structure

compas-fairness-audit/
    README.md                        - This file
    requirements.txt                 - Python dependencies
    LICENSE                          - MIT License
    .gitignore                       - Git ignore file
    
    notebooks/
        01_eda_and_modeling.ipynb    - Data cleaning, EDA, logistic regression
        02_explainability.ipynb      - SHAP, LIME, DiCE analysis
        03_disparate_impact.ipynb    - AIR, ME, SMD, intersectional analysis
    
    outputs/
        governance_memo.pdf          - Explainability findings memo
        compliance_memo.pdf          - Disparate impact findings memo
        fpr_fnr_disparity_chart.png  - Publication-quality figure


## Python Libraries Used

Core Data Manipulation:
- pandas (version 1.5.0 or higher) - Data manipulation and analysis
- numpy (version 1.23.0 or higher) - Numerical computations

Visualization:
- matplotlib (version 3.6.0 or higher) - Base plotting library
- seaborn (version 0.12.0 or higher) - Statistical visualizations

Statistical Modeling:
- statsmodels (version 0.13.0 or higher) - Logistic regression with formula interface
- scipy (version 1.9.0 or higher) - Statistical functions and hypothesis tests

Machine Learning:
- scikit-learn (version 1.1.0 or higher) - Model building, preprocessing, evaluation

Explainability:
- shap (version 0.42.0 or higher) - SHAP values and visualizations
- lime (version 0.2.0 or higher) - Local interpretable explanations
- dice-ml (version 0.10 or higher) - Counterfactual explanations

Fairness Metrics:
- solas-ai - Adverse impact ratio and disparate impact calculations


## Instructions for Reproducing the Results

Step 1: Clone the Repository

    git clone https://github.com/username/compas-fairness-audit.git
    cd compas-fairness-audit

Step 2: Install Dependencies

    pip install pandas numpy matplotlib seaborn statsmodels scipy scikit-learn shap lime dice-ml solas-ai

Or check if libraries are already installed:

    pip list

Step 3: Dataset

The analysis uses the COMPAS recidivism dataset from ProPublica. Data loads automatically from URL:

    url = "https://raw.githubusercontent.com/propublica/compas-analysis/master/compas-scores-two-years.csv"

Step 4: Run the Analysis

Option A - Google Colab:
1. Upload notebooks to Google Colab
2. Run installation cells first (!pip install shap lime dice-ml solas-ai)
3. Execute cells sequentially from top to bottom

Option B - Local Jupyter:
1. Install Jupyter: pip install jupyter
2. Launch: jupyter notebook
3. Open notebooks and run cells sequentially

Option C - Python Scripts:
1. Run: python scripts/01_eda_and_modeling.py
2. Run: python scripts/02_explainability.py
3. Run: python scripts/03_disparate_impact.py


## Analysis Summary

Part 1: EDA and Logistic Regression

- Data cleaning and filtering (days_b_screening_arrest, is_recid, c_charge_degree, score_text)
- Descriptive statistics and cross-tabulations by race and sex
- Logistic regression predicting high-risk COMPAS scores
- Confusion matrices and error rates (FPR, FNR) by racial group
- Odds ratio to relative risk conversions

Part 2: Explainability Analysis

- SHAP beeswarm summary plot showing global feature importance
- SHAP waterfall plots for highest/lowest risk individuals by race
- LIME explanations for the same four individuals
- Comparison of SHAP vs LIME feature attributions
- DiCE counterfactual explanations with immutable feature flags

Part 3: Disparate Impact Audit

- Adverse Impact Ratio (AIR) for race and sex using manual and SolasAI calculations
- Marginal Effect (ME) measuring absolute selection rate differences
- Standardized Mean Difference (SMD) for effect size comparison
- Intersectional analysis (race x sex) identifying worst-affected subgroups
- Two-proportion z-tests for FPR and FNR statistical significance
- Publication-quality grouped bar chart of error rate disparities


## Key Findings

Explainability Findings:
- priors_count and age are dominant predictors across both SHAP and LIME
- One counterfactual required changing sex (Female to Male), flagging potential gender bias
- SHAP and LIME agree on top features but show only 1-2 out of 5 overlap in secondary features

Disparate Impact Findings:
- AIR for race falls outside the 0.80-1.25 acceptable range
- Intersectional analysis reveals compounded disadvantage for specific race-sex subgroups
- FPR and FNR disparities between racial groups are statistically significant (p < 0.05)
- African-American defendants face different error rate patterns than Caucasian defendants


## Metrics Reference

Adverse Impact Ratio (AIR):
- Formula: Selection Rate (Unprivileged) / Selection Rate (Privileged)
- Threshold: AIR < 0.80 indicates potential adverse impact (four-fifths rule)

Marginal Effect (ME):
- Formula: Selection Rate (Unprivileged) - Selection Rate (Privileged)
- Interpretation: Absolute difference in selection rates

Standardized Mean Difference (SMD):
- Formula: (Mean_Group - Mean_Reference) / Pooled_SD
- Interpretation: < 0.2 small, 0.2-0.5 medium, 0.5-0.8 large, > 0.8 very large

False Positive Rate (FPR):
- Formula: FP / (FP + TN)
- Interpretation: Rate of incorrect high-risk classifications among non-recidivists

False Negative Rate (FNR):
- Formula: FN / (FN + TP)
- Interpretation: Rate of missed high-risk classifications among actual recidivists


## Governance Documents

Two memos are produced as part of this analysis:

1. Governance Memo (Explainability): Summarizes SHAP, LIME, and DiCE findings for a hypothetical court auditor, including methodological limitations and monitoring recommendations.

2. Compliance Memo (Disparate Impact): Summarizes AIR, ME, SMD, and error rate disparity findings for a hypothetical regulator, including metrics used and limitations.


## Notes on Reproducibility

1. Random Seed: Train/test split uses random_state=42 for reproducibility
2. Data Filtering: Standard ProPublica filtering criteria applied
3. Reference Groups: Caucasian (race) and Male (sex) used as reference groups
4. Threshold: Classification threshold is 0.5 for predicted probabilities
5. Minimum Sample Size: Intersectional subgroups require n >= 30 for inclusion


## References

- Angwin, J., Larson, J., Mattu, S., & Kirchner, L. (2016). Machine Bias. ProPublica.
- ProPublica COMPAS Analysis: https://github.com/propublica/compas-analysis
- SHAP: https://github.com/slundberg/shap
- LIME: https://github.com/marcotcr/lime
- DiCE: https://github.com/interpretml/DiCE


## License

MIT License. See LICENSE file for details.
