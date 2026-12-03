# Predicting Termination of Oncology Clinical Trials

Can we tell, from the information in a trial's registration, whether a cancer trial will **complete** or be **terminated early**?

This project uses about 28,500 interventional oncology trials from [ClinicalTrials.gov](https://clinicaltrials.gov) to train machine learning models that estimate a trial's risk of termination, and to identify which design features are linked with higher risk.

## Why it matters

Around 1 in 5 of the cancer trials in this dataset were terminated. A terminated trial uses up funding and patients' time and goodwill without producing a full answer. If sponsors can spot high-risk designs early, they can change them (add sites, rethink the design, secure funding) before recruitment starts.

## Results

| Model | ROC-AUC (test set) | PR-AUC (test set) |
|---|---|---|
| Random guess | 0.50 | 0.21 |
| Logistic regression (baseline) | 0.63 | 0.30 |
| **XGBoost** | **0.665** | **0.34** |

* **5-fold cross-validation** (XGBoost, training set): ROC-AUC 0.660 ± 0.010, so performance is stable.
* **Predicting the future:** trained on trials started 2005–2014 and tested on trials started 2015–2018, XGBoost scored ROC-AUC **0.64**. The signal holds up over time, with only a small drop.
* At a 0.5 threshold, the model catches **61% of terminated trials**, but only about 1 in 3 trials it flags actually terminates. So it's useful for **ranking trials by risk**, not for confidently predicting any single trial.

The performance is modest, and that is an honest finding. Registration data captures a trial's design, but many terminations are caused by things the registry doesn't record, like slow recruitment, funding changes or company strategy.

### What's linked with termination

![SHAP summary](figures/shap_summary.png)

* **Number of sites:** trials run at many sites are terminated less often. Single-site trials are the riskiest.
* **US sites:** trials with US sites had a higher termination risk, even after accounting for other factors.
* **Phase:** Phase 1/2 and Phase 2 trials are terminated most often (about 25–29%), and Phase 3/4 less often.
* **Randomisation:** non-randomised trials are terminated more often than randomised ones (23% vs 18%).
* **Cancer type:** leukaemia, lung and kidney/bladder trials have the highest termination rates (about 25–26%). Ovarian/gynaecological, prostate and breast trials have the lowest (about 19%).

These are **associations, not causes**.

## Method

1. **Data:** all interventional trials matching "cancer" on ClinicalTrials.gov with a final status of Completed or Terminated (53,155 trials).
2. **Filtering** (28,488 trials kept):
   - **Started 2005–2018.** Before 2005, registration wasn't standard. After 2018, the data is biased because many trials are still running.
   - **Registered within 12 months of starting.** Trials registered late were terminated far less often (10% vs 22%). This is mostly because some trials are only registered once they've finished successfully, which would leak the outcome.
3. **Avoiding data leakage:** only information available at registration is used. Actual enrolment, results and completion dates are excluded, because they directly reflect whether the trial stopped early.
4. **Features (42):** phase, randomisation, masking, intervention model, primary purpose, sponsor type, number of collaborators, sites and countries, intervention types, numbers of outcomes, age groups, sex, cancer type and start year.
5. **Models:** logistic regression (an explainable baseline) and XGBoost (gradient-boosted trees), both with class weighting for the 21% / 79% imbalance.
6. **Evaluation:** 80/20 stratified train/test split, 5-fold cross-validation, and a time-based split.
7. **Interpretation:** SHAP values (XGBoost) and odds ratios (logistic regression).

## Limitations

- The CSV export doesn't include eligibility criteria, the number of arms, data monitoring committees or the "why stopped" reason.
- Site lists can be updated during a trial, so the number of sites may leak a small amount of information.
- All terminations are treated the same, but stopping early for safety or clear benefit is the system working as it should.
- Cancer types are identified with simple keyword matching.

## Next steps

- Add eligibility-criteria text using NLP (TF-IDF or BioBERT).
- Predict only **recruitment-related** terminations, which are the most preventable.
- Calibrate probabilities, and add sponsor track record as a feature.

## How to run it

```bash
pip install -r requirements.txt
```

1. Download the data: on [ClinicalTrials.gov](https://clinicaltrials.gov), search Condition = `cancer`, Study type = Interventional, Status = Completed + Terminated. Then choose **Download → CSV → all studies, all available fields**.
2. Save it as `data/ctg-studies.csv`. It's about 200 MB, so it isn't stored in this repo.
3. Open `trial_termination.ipynb` and run all cells.

## Repo structure

```
├── trial_termination.ipynb   # full analysis with explanations
├── src/features.py           # turns the raw CSV into model features
├── figures/                  # charts produced by the notebook
├── data/                     # put ctg-studies.csv here (not committed)
└── requirements.txt
```

*Data: ClinicalTrials.gov, U.S. National Library of Medicine. Downloaded December 2026.*
