# Customer Churn Prediction for Business Retention

Statistical Machine Learning, final group project (Option 2). We predict which telecom customers are likely to
cancel their subscription, explain *why*, and turn the predictions into a cost-aware retention campaign.

**Team:** Umarkhon Azizkhonov, Babadjanov Bekzad, Ismatillokhon Marufkhonov, Mamanbiy Pirnazarov, Omonov Sherzod, Edem Veliev

| Deliverable | Where |
|---|---|
| Analysis notebook (EDA → preprocessing → 7 models → evaluation → interpretation → recommendations) | [`notebooks/churn_prediction.ipynb`](notebooks/churn_prediction.ipynb) |
| Figures and result tables | [`results/figures/`](results/figures), [`results/tables/`](results/tables) |
| Final report (PDF, 11 pages) | [`report/churn_report.pdf`](report/churn_report.pdf) |
| Presentation slides (10 slides, speaker notes included) | [`slides/churn_presentation.pptx`](slides/churn_presentation.pptx), [`slides/churn_presentation.pdf`](slides/churn_presentation.pdf) |
| Interactive demo (Streamlit) | [`app/streamlit_app.py`](app/streamlit_app.py) |

## Results at a glance

* **Data:** 7,043 customers, 19 features, 26.5% churners (Kaggle *Telco Customer Churn*). Stratified 80/20 split;
  the test set (1,409 customers) is used once, at the end.
* **Models:** logistic regression, decision tree, random forest, gradient boosting, SVM (RBF), k-NN and Naive Bayes,
  each tuned with 5-fold stratified CV (selection metric: PR-AUC), plus two baselines (majority class and a
  contract-type rule).
* **Final model: L1-regularised logistic regression with a `log(1 + tenure)` feature.** It was statistically tied
  with gradient boosting and random forest (paired bootstrap), had the best calibration, and is fully interpretable.

| Model (test set) | ROC-AUC [95% CI] | PR-AUC | Recall | Precision | F1 |
|---|---|---|---|---|---|
| **Logistic regression (final)** | **0.848** [0.826, 0.869] | **0.665** | 0.70 | 0.58 | **0.63** |
| Gradient boosting | 0.847 [0.825, 0.868] | 0.662 | 0.79 | 0.52 | 0.63 |
| Random forest | 0.845 [0.822, 0.865] | 0.654 | 0.72 | 0.56 | 0.63 |
| Baseline: contract-type rule | 0.737 [0.716, 0.757] | 0.414 | 0.88 | 0.43 | 0.57 |

Each model's threshold maximises F1 on out-of-fold *training* predictions; see the notebook for all models and metrics.

* **Main churn drivers** (adjusted odds ratios, statsmodels): month-to-month contract (**4.5×** the odds of a
  two-year contract), fibre-optic internet (**2.6×** DSL), short tenure, electronic-check payment (**1.45×**), and no
  online security or tech support (≈0.7×). Gender has no effect. Senior status is not significant once services and
  contract are accounted for.
* **Business use:** a threshold chosen to maximise expected campaign value (illustrative assumptions: $50 offer, 30%
  success rate, 12 months of revenue saved) earns about **1.8× the net value of contacting everyone**, and 12% more
  than the "contact all month-to-month customers" rule.

## How to run

Requires **Python 3.11+** (tested with 3.13).

```bash
git clone https://github.com/sherzodbeek/customer-curn-prediction.git
cd customer-curn-prediction
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # also installs the project's `churn` package (src/churn) in editable mode
```

### 1. Get the dataset
The dataset is **not stored in the repository**. Download it with:

```bash
python scripts/download_data.py
```

This uses [`kagglehub`](https://github.com/Kaggle/kagglehub) to fetch
[blastchar/telco-customer-churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) (public, **no
Kaggle API token needed**) and saves `data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv`. The notebook calls the same
function, so this step is optional. **Offline alternative:** download the CSV from the Kaggle page by hand and put it
at that path.

### 2. Run the analysis
Open `notebooks/churn_prediction.ipynb` in Jupyter and run all cells, or execute it headless:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/churn_prediction.ipynb
```

It takes about 3 minutes on a laptop. It regenerates every figure in `results/figures/`, every table in
`results/tables/`, the final model `results/models/final_model.joblib`, and the scored test customers. All randomness
is seeded (`random_state = 42`), so results are reproducible.

### 3. Launch the demo

```bash
streamlit run app/streamlit_app.py
```

The app loads the saved model and has four tabs:
* **Score a customer:** pick or edit a customer; see their churn risk, an explanation of the score, and *what-if*
  retention levers (e.g. switch to a one-year contract).
* **Rank the customer base:** test customers (or an uploaded CSV) ranked by risk and expected value of an offer, with
  a CSV download.
* **Campaign simulator:** campaign value against the decision threshold; the sidebar sliders change the offer cost,
  success rate and value horizon.
* **About the model:** performance and responsible-use notes.

### 4. Run the tests

```bash
pytest
```

The tests cover data cleaning, feature engineering, leakage-free pipeline behaviour and the evaluation metrics.

### 5. Rebuild the report (optional)

```bash
python report/build_report.py
```

This regenerates `report/churn_report.html` from the CSV tables and figures of the latest notebook run, then prints it
to `report/churn_report.pdf` with headless Google Chrome or Chromium. Without Chrome, open the HTML file in a browser
and use *Print → Save as PDF*.

## Demo outline (5–7 minutes)

1. **Dataset loading (1 min):** run `python scripts/download_data.py`, or show notebook Section 1: shape, the 26.5%
   churn rate and the 11 blank `TotalCharges` rows.
2. **Main analysis (1.5 min):** notebook Section 3: churn by contract, tenure and fibre (Figures 3–5) and how each
   finding shaped the modelling.
3. **Model results (1.5 min):** Section 6: the test-set comparison table, ROC/PR curves and the paired bootstrap
   (the top three models are tied), then why logistic regression was chosen.
4. **Final prediction example (1.5 min):** in the Streamlit app, open *Score a customer*, pick a high-risk
   month-to-month fibre customer, show the risk and its explanation, then switch the contract to one year in the
   *what-if* table and watch the risk drop.
5. **Practical usefulness (1 min):** *Campaign simulator* tab: move the offer-cost slider and show how the
   profit-optimal threshold and the contact list change; finish on the recommendations.

## Repository structure

```
├── app/streamlit_app.py        # interactive demo
├── data/raw/                   # dataset goes here (downloaded, not committed)
├── notebooks/churn_prediction.ipynb
├── report/                     # build_report.py + report.css → churn_report.html → churn_report.pdf
├── results/
│   ├── figures/                # all figures (PNG) used in the notebook, report and slides
│   ├── models/                 # final_model.joblib (written by the notebook)
│   └── tables/                 # every result table as CSV
├── scripts/download_data.py
├── slides/                     # presentation (PPTX + PDF)
├── src/churn/                  # reusable project code
│   ├── config.py               # paths, seed, column groups
│   ├── data.py                 # download, load, clean, stratified split
│   ├── eda.py                  # chi-square / Cramér's V, Mann-Whitney tests
│   ├── features.py             # FeatureEngineer + ColumnTransformer (scaling, one-hot)
│   ├── models.py               # 7 model specs with search spaces, baselines, CV tuning
│   ├── evaluation.py           # metrics, thresholds, bootstrap CIs, lift, campaign value
│   ├── interpret.py            # coefficients, statsmodels odds ratios, per-customer explanations
│   └── plots.py                # shared chart style
├── tests/                      # pytest unit tests
├── requirements.txt
└── pyproject.toml
```

## Methodology notes

* **No leakage:** the test set is split off right after cleaning. Scaling, encoding and SMOTE are pipeline steps
  that are re-fitted inside every CV fold. Thresholds are chosen on out-of-fold training predictions, never on the
  test set. The only pre-split cleaning step (blank `TotalCharges` → 0 for the 11 customers with `tenure = 0`) is a
  rule applied to each row on its own.
* **Class imbalance:** no resampling, class weights and SMOTE were compared with threshold tuning by CV. Threshold
  tuning matched or beat the others on F1 and kept the probabilities calibrated, so it was adopted.
* **Feature engineering:** seven candidate features were tested in a CV ablation; only the log transforms of tenure
  and total charges improved PR-AUC (for logistic regression), so only they were kept.
* **Statistical inference:** a separate unpenalised logistic regression (statsmodels) on a non-collinear design
  gives odds ratios with 95% CIs and p-values. Model comparisons use paired bootstrap tests on the test set.

## Limitations and ethics (summary)

The data is a fictional IBM sample snapshot with no time dimension or usage/complaint data. Odds ratios are
associations, not causal effects. The campaign economics are assumptions to be replaced with real figures. Gender
and age add almost nothing to accuracy and can be dropped. The score should be used to *offer* retention benefits,
never to deny service or raise prices. See Section 9 of the notebook and the report for details.

## References

* Kaggle: Telco Customer Churn, https://www.kaggle.com/datasets/blastchar/telco-customer-churn (IBM sample data).
* Pedregosa et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR* 12, 2825–2830.
* Seabold & Perktold (2010). statsmodels: Econometric and statistical modeling with Python. *Proc. SciPy*.
* Lundberg & Lee (2017). A Unified Approach to Interpreting Model Predictions (SHAP). *NeurIPS*.
* Chawla et al. (2002). SMOTE: Synthetic Minority Over-sampling Technique. *JAIR* 16, 321–357.
* James, Witten, Hastie & Tibshirani (2021). *An Introduction to Statistical Learning*, 2nd ed. Springer.
