"""Build the final report (HTML + PDF) from the notebook's result tables and figures.

Run the notebook first, then:
    python report/build_report.py

Writes report/churn_report.html and, if Google Chrome or Chromium is installed, prints it to
report/churn_report.pdf. Without Chrome, open the HTML file in a browser and use "Print -> Save as PDF".
Tables are read from results/tables/*.csv, so the numbers always match the latest notebook run.
"""

import html
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "tables"
REPORT_DIR = ROOT / "report"
HTML_PATH = REPORT_DIR / "churn_report.html"
PDF_PATH = REPORT_DIR / "churn_report.pdf"

CHROME_CANDIDATES = [
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Chromium.app/Contents/MacOS/Chromium",
    "google-chrome",
    "chromium",
    "chromium-browser",
    "chrome",
]


def read(name: str, index_col=0) -> pd.DataFrame:
    path = TABLES / f"{name}.csv"
    if not path.exists():
        sys.exit(f"Missing {path}. Run notebooks/churn_prediction.ipynb first.")
    return pd.read_csv(path, index_col=index_col)


def table(rows: list[list], header: list[str], numeric: set[int] = frozenset(), highlight: set[int] = frozenset()) -> str:
    """HTML table; ``numeric`` are right-aligned column positions, ``highlight`` are row positions."""
    head = "".join(f'<th class="{"num" if i in numeric else ""}">{html.escape(h)}</th>' for i, h in enumerate(header))
    body = []
    for r, row in enumerate(rows):
        cells = "".join(f'<td class="{"num" if i in numeric else ""}">{cell}</td>' for i, cell in enumerate(row))
        body.append(f'<tr class="{"highlight" if r in highlight else ""}">{cells}</tr>')
    return f'<table class="data"><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table>'


def figure(name: str, caption: str, width_class: str = "") -> str:
    return (f'<figure class="{width_class}"><img src="../results/figures/{name}.png" alt="{html.escape(caption)}">'
            f"<figcaption>{caption}</figcaption></figure>")


def money(x: float) -> str:
    return f"${x:,.0f}"


def build_html() -> str:
    split = read("train_test_split")
    ablation = read("feature_ablation")
    imbalance = read("imbalance_comparison", index_col=[0, 1])
    cv = read("cv_results")
    test = read("test_metrics")
    paired = read("paired_bootstrap", index_col=[0, 1])
    odds = read("inference_odds_ratios")
    strategies = read("campaign_strategies")
    segments = read("risk_value_segments", index_col=[0, 1])
    fairness = read("fairness_by_group")
    rationale = read("model_rationale")

    lr = test.loc["Logistic Regression"]
    n_train, n_test = int(split.loc["train", "customers"]), int(split.loc["test", "customers"])

    # ---- tables
    ablation_rows = [[html.escape(idx), f"{r['Logistic Regression PR-AUC']:.3f}", f"{r['Logistic Regression SD']:.3f}",
                      f"{r['Gradient Boosting PR-AUC']:.3f}", f"{r['Gradient Boosting SD']:.3f}"] for idx, r in ablation.iterrows()]
    ablation_table = table(ablation_rows, ["Feature set", "LR PR-AUC", "SD", "GB PR-AUC", "SD"], numeric={1, 2, 3, 4},
                           highlight={2})

    imbalance_rows = [[m.replace("Logistic Regression", "LR").replace("Gradient Boosting", "GB"), html.escape(s),
                       f"{r.roc_auc:.3f}", f"{r.pr_auc:.3f}", f"{r.precision:.3f}", f"{r.recall:.3f}", f"{r.f1:.3f}", f"{r.brier:.3f}"]
                      for (m, s), r in imbalance.iterrows()]
    imbalance_table = table(imbalance_rows, ["Model", "Strategy", "ROC-AUC", "PR-AUC", "Precision", "Recall", "F1", "Brier"],
                            numeric={2, 3, 4, 5, 6, 7}, highlight={3, 7})

    model_rows = [[f"<b>{html.escape(m)}</b>", html.escape(r["tuned hyper-parameters"]), html.escape(r["statistical rationale"])]
                  for m, r in rationale.iterrows()]
    model_table = table(model_rows, ["Model", "Tuned hyper-parameters", "Why it is included"])

    cv_rows = []
    for m, r in cv.iterrows():
        best = "" if pd.isna(r["best_params"]) else html.escape(str(r["best_params"]))
        cv_rows.append([html.escape(m), f"{r.cv_pr_auc_mean:.3f} ± {r.cv_pr_auc_std:.3f}",
                        f"{r.cv_roc_auc_mean:.3f} ± {r.cv_roc_auc_std:.3f}", best])
    cv_table = table(cv_rows, ["Model", "CV PR-AUC", "CV ROC-AUC", "Selected hyper-parameters"], numeric={1, 2}, highlight={0})

    test_rows = [[html.escape(m), f"{r.threshold:.2f}", f"{r.accuracy:.3f}", f"{r.precision:.3f}", f"{r.recall:.3f}", f"{r.f1:.3f}",
                  f"{r.roc_auc:.3f} {r.roc_auc_95ci}", f"{r.pr_auc:.3f}", f"{r.brier:.3f}"] for m, r in test.iterrows()]
    test_table = table(test_rows, ["Model", "Thr.", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC [95% CI]", "PR-AUC", "Brier"],
                       numeric={1, 2, 3, 4, 5, 6, 7, 8}, highlight={0})

    paired_rows = []
    for comparison in dict.fromkeys(paired.index.get_level_values(0)):
        roc, pr = paired.loc[(comparison, "ROC-AUC")], paired.loc[(comparison, "PR-AUC")]
        paired_rows.append([html.escape(comparison), f"{roc.difference:+.3f} [{roc.ci_low:+.3f}, {roc.ci_high:+.3f}]", f"{roc.p_value:.3f}",
                            f"{pr.difference:+.3f} [{pr.ci_low:+.3f}, {pr.ci_high:+.3f}]", f"{pr.p_value:.3f}"])
    paired_table = table(paired_rows, ["Comparison", "Δ ROC-AUC [95% CI]", "p", "Δ PR-AUC [95% CI]", "p"], numeric={1, 2, 3, 4})

    strategy_rows = [[html.escape(s), f"{int(r.customers_targeted):,}", f"{int(r.churners_reached)} ({r.share_of_churners_reached:.0%})",
                      money(r.campaign_cost), money(r.expected_revenue_saved), f"<b>{money(r.net_value)}</b>",
                      "" if pd.isna(r.value_per_contact) else money(r.value_per_contact)] for s, r in strategies.iterrows()]
    best_strategy = int(strategies["net_value"].to_numpy().argmax())
    strategy_table = table(strategy_rows, ["Strategy (test set, 1,409 customers)", "Contacted", "Churners reached", "Cost",
                                           "Revenue saved", "Net value", "Per contact"], numeric={1, 2, 3, 4, 5, 6},
                           highlight={best_strategy})

    segment_rows = [[html.escape(risk), html.escape(value.split(" (")[0].replace(" value", "")), f"{int(r.customers)}", f"{r.churn_rate:.0%}",
                     money(r.expected_revenue_at_risk), html.escape(r["recommended action"])] for (risk, value), r in segments.iterrows()]
    segment_table = table(segment_rows, ["Risk tier", "Value", "Customers", "Churn rate", "Revenue at risk (12 mo)", "Recommended action"],
                          numeric={2, 3, 4})

    fairness_rows = [[html.escape(g), f"{int(r.customers)}", f"{r['churn rate']:.0%}", f"{r['flagged rate']:.0%}", f"{r.recall:.2f}",
                      f"{r['false positive rate']:.2f}"] for g, r in fairness.iterrows()]
    fairness_table = table(fairness_rows, ["Group (test set)", "Customers", "Churn rate", "Flagged", "Recall", "False-positive rate"],
                           numeric={1, 2, 3, 4, 5})

    def odds_text(name: str) -> str:
        r = odds.loc[name]
        return f"OR {r.odds_ratio:.2f} (95% CI {r.ci_low:.2f}–{r.ci_high:.2f})"

    profit = strategies.loc[[s for s in strategies.index if s.startswith("Model, profit")][0]]
    everyone = strategies.loc["Contact everyone"]
    rule = strategies.loc["Rule: all month-to-month customers"]

    css = (REPORT_DIR / "report.css").read_text()
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Customer Churn Prediction for Business Retention</title>
<style>{css}</style></head><body>

<section class="title-page">
  <div>
    <div class="kicker">Statistical Machine Learning · Final Group Project · Option 2</div>
    <h1>Customer Churn Prediction for Business Retention</h1>
    <div class="subtitle">Predicting which telecom customers will leave, explaining why, and turning the predictions into
    a cost-aware retention campaign.</div>
    <table class="meta">
      <tr><td>Team members</td><td>Umarkhon&nbsp;Azizkhonov, Babadjanov&nbsp;Bekzad, Ismatillokhon&nbsp;Marufkhonov, Mamanbiy&nbsp;Pirnazarov, Omonov&nbsp;Sherzod, Edem&nbsp;Veliev</td></tr>
      <tr><td>Dataset</td><td>Telco Customer Churn (Kaggle, blastchar; IBM sample data), 7,043 customers</td></tr>
      <tr><td>Code repository</td><td><a href="https://github.com/sherzodbeek/customer-curn-prediction">github.com/sherzodbeek/customer-curn-prediction</a></td></tr>
      <tr><td>Date</td><td>December 2026</td></tr>
    </table>
    <p class="small note">Figure numbers follow the notebook (<code>notebooks/churn_prediction.ipynb</code>; images in <code>results/figures/figNN_*.png</code>). Only the figures central to the argument are reproduced in this report.</p>
  </div>
  <div class="abstract">
    <h3>Summary</h3>
    <p>About 26.5% of the company's customers churned. We compared seven statistical learning models (logistic regression,
    decision tree, random forest, gradient boosting, SVM, k-NN, Naive Bayes) against two baselines. Each was tuned by
    5-fold stratified cross-validation, and all were evaluated once on a held-out test set. The selected model is an
    <b>L1-regularised logistic regression with a log-tenure feature</b>: test ROC-AUC {lr.roc_auc:.3f} (95% CI
    {lr.roc_auc_95ci}), PR-AUC {lr.pr_auc:.3f}. It is statistically tied with gradient boosting and random forest, has
    the best-calibrated probabilities and is fully interpretable. Churn is driven by <b>month-to-month contracts</b>
    ({odds_text("Contract_Month-to-month")} vs two-year), <b>fibre-optic internet</b> ({odds_text("InternetService_Fiber optic")}
    vs DSL), <b>short tenure</b> and <b>electronic-check payment</b>; security and tech-support add-ons are protective.
    Used with a profit-optimal threshold, the model earns {profit.net_value / everyone.net_value:.1f}× the net value of
    contacting every customer under illustrative campaign assumptions.</p>
  </div>
</section>

<h2><span class="num">1</span>Problem statement</h2>
<p>Customer churn (cancelling a subscription) is a direct loss of recurring revenue. In this dataset the customers who
left were paying about <b>$139k per month, 30.5% of monthly revenue</b>. Keeping a customer is cheaper than acquiring a new
one, so a telecom operator wants to find customers who are likely to leave <i>before</i> they do, and offer them an incentive
to stay.</p>
<p>The decision the model supports is <b>which customers the retention team should contact each month</b>. The two possible
errors have very different costs. A missed churner (false negative) loses months of revenue. An unnecessary offer (false
positive) costs one incentive. We frame the task as <b>supervised binary classification</b> of <code>Churn</code> (Yes/No)
from the customer's profile, services, contract and billing information. Our aim is not just accuracy but three things:
(i) a well-ranked, calibrated risk score, (ii) a decision rule that weighs the two error costs, and (iii) an
interpretation that tells the business <i>why</i> customers leave.</p>

<h2><span class="num">2</span>Dataset description</h2>
<p>The Kaggle <i>Telco Customer Churn</i> dataset (IBM sample data) has <b>7,043 customers and 21 columns</b>: an ID, the target
<code>Churn</code>, and 19 features in four groups. <b>Demographics:</b> gender, senior citizen, partner, dependents.
<b>Services:</b> phone, multiple lines, internet type (DSL / fibre optic / none) and six internet add-ons (online security,
backup, device protection, tech support, streaming TV/movies). <b>Account:</b> tenure in months, contract type.
<b>Billing:</b> paperless billing, payment method, monthly and total charges. Three features are numeric; the rest are
categorical.</p>
<p><b>Data quality.</b> <code>TotalCharges</code> is stored as text and is blank for 11 customers. All 11 have
<code>tenure = 0</code>: they have not been billed yet, so the blank is set to 0. This deterministic rule, applied to each
row on its own, cannot leak information (a median imputer would invent billing history). There are no duplicate IDs and
no other missing values. <code>SeniorCitizen</code> (0/1) was recoded to Yes/No like the other binary columns. The target
is <b>imbalanced: 1,869 churners (26.5%)</b>.</p>
<p><b>Hold-out design.</b> Immediately after cleaning, the data was split 80/20, stratified by churn, into a training set
({n_train:,} customers) and a test set ({n_test:,}), both with a 26.5% churn rate. All exploration, preprocessing fits,
tuning and threshold choices used only the training set. The test set was used once, for the final evaluation.</p>

<h2><span class="num">3</span>Exploratory data analysis</h2>
{figure("fig03_churn_by_key_attributes", "<b>Figure 3.</b> Churn rate by contract, internet service, payment method and senior status (training set). Dashed line: overall churn rate.", "w85")}
<p><b>Contract type is the strongest single factor</b> (Figure 3): month-to-month customers churn at 43% against 11% (one
year) and 3% (two years). Fibre-optic customers churn at 42%, twice the DSL rate, even though fibre is the premium product.
That points to a price or quality problem. Electronic-check payers churn at 46%, about three times the rate of customers
on automatic payment. Senior citizens churn at 41% vs 24%; the inference model in Section 7 tests whether this is about
age or about the services seniors buy.</p>
{figure("fig04_churn_by_tenure_and_charges", "<b>Figure 4.</b> Churn rate by tenure band and by monthly-charge band.")}
<p><b>Churn is concentrated early in the customer lifetime</b> (Figure 4): 52% of customers in their first six months churn,
falling to 10% after four years. The decline is steep and then levels off, a non-linear pattern that motivated a
<code>log(1 + tenure)</code> feature. Churn also rises with the monthly bill, from 11% under $35 to over 30% above $75.
Mann-Whitney tests confirm the differences (tenure: medians 10 vs 38 months, rank-biserial r = −0.47; monthly charges:
$80 vs $64, r = +0.25; all p &lt; 10<sup>−30</sup>).</p>
<div class="two-col">
{figure("fig05_contract_x_internet", "<b>Figure 5.</b> Churn rate by contract × internet service: month-to-month fibre customers churn at ≈55%.")}
{figure("fig06_addon_services", "<b>Figure 6.</b> Internet customers with online security or tech support churn at about a third of the rate of those without.")}
</div>
<p><b>Interactions and add-ons.</b> The risks add up: month-to-month fibre customers are the largest and riskiest cell (≈55%
churn, Figure 5). Protective add-ons are linked to staying (Figure 6). <b>Association strength:</b> chi-square tests are
significant for 14 of 16 categorical features; ranked by Cramér's V, contract (0.41) leads, followed by online security,
tech support, internet type and payment method (0.31–0.35). <b>Gender is unrelated to churn</b> (p = 0.87).
<b>Multicollinearity:</b> TotalCharges correlates 0.89 with tenure (it is roughly tenure × monthly charges), and the
subscribed services explain <b>99.9% of the variance of MonthlyCharges</b> (R² = 0.999). The bill is a price tag on the
service bundle. This matters for interpreting coefficients, not for prediction.</p>
<div class="callout"><b>How the EDA shaped the modelling.</b> Imbalance → stratified split/CV, PR-AUC as tuning metric, imbalance strategies compared,
threshold tuned. Non-linear tenure → log feature. Redundant "No internet service" levels → add-ons collapsed to 0/1.
Collinearity → regularised logistic regression and a reduced design for inference. Contract × fibre interaction → tree ensembles included.</div>

<h2><span class="num">4</span>Preprocessing and feature engineering</h2>
<p>Every model is a single scikit-learn <code>Pipeline</code>: (1) a rule-based <code>FeatureEngineer</code> that collapses
the seven add-on columns to 0/1 ("No internet service" is already recorded by <code>InternetService</code>, so one-hot
encoding it would create seven perfectly collinear dummies) and adds engineered features; (2) a <code>ColumnTransformer</code>
that <b>standardises</b> numeric columns (for logistic regression, SVM and k-NN; trees get raw values), turns Yes/No columns
into one 0/1 column and <b>one-hot encodes</b> contract, internet service and payment method (with
<code>handle_unknown="ignore"</code>); (3) optionally a resampler; (4) the classifier. Because scaling, encoding and
resampling are pipeline steps, they are <b>re-fitted inside every cross-validation fold</b>, so no information from
validation or test data leaks into training. The 19 raw columns become 28 model inputs.</p>
<div class="table-block"><div class="table-caption"><b>Table 1.</b> Cross-validated ablation of engineered features (5-fold CV on the
training set, same folds; LR = logistic regression, GB = gradient boosting, preliminary hyper-parameters).</div>{ablation_table}</div>
<p><b>Feature selection by evidence.</b> Seven candidate features came from the EDA (Table 1). Only the <b>log transforms</b> improved
cross-validated PR-AUC, by +0.011 for logistic regression (as the tenure curve suggested). Trees are unaffected, since a
monotone transform does not change their splits. Bill change, service count, autopay flag, new-customer flag and an explicit
contract × fibre interaction added nothing, so they were left out of the final feature set.</p>
<div class="table-block"><div class="table-caption"><b>Table 2.</b> Class-imbalance strategies (5-fold CV on the training set; metrics at
each strategy's decision rule; Brier = mean squared error of the probabilities).</div>{imbalance_table}</div>
<p><b>Class imbalance.</b> We compared no adjustment, class weights, SMOTE (generated inside each training fold only) and
threshold tuning, with the F1-optimal threshold chosen by an inner CV (Table 2). No strategy improves ranking quality
(ROC/PR-AUC), and SMOTE lowers it, because synthetic customers interpolated between one-hot vectors are unrealistic. The
strategies mainly move the decision boundary. Threshold tuning gave the best F1 for both models <b>and kept the
probabilities calibrated</b> (Brier 0.133 vs 0.154–0.163 for class weights/SMOTE). Calibrated probabilities are needed
for the expected-value analysis in Section 8, so <b>we train on the original data and tune the decision threshold</b> on
out-of-fold training predictions.</p>

<h2><span class="num">5</span>Models</h2>
<p>We trained seven models from the course and two baselines that any useful model must beat: the <b>majority class</b> and
a <b>contract-type rule</b> (risk = training churn rate of the customer's contract type). Hyper-parameters were tuned by
<b>5-fold stratified CV on the training set</b>: grid search, or randomised search for the two tree ensembles. All models
used the same folds, with <b>PR-AUC</b> as the selection metric because it focuses on how well the minority class is ranked.</p>
<div class="table-block breakable"><div class="table-caption"><b>Table 3.</b> Candidate models, tuned hyper-parameters and the statistical reasoning for each.</div>{model_table}</div>
<div class="table-block"><div class="table-caption"><b>Table 4.</b> Cross-validated performance of the tuned models (mean ± SD over 5 folds).</div>{cv_table}</div>
<p>All models clearly beat the baselines. Logistic regression has the highest CV PR-AUC, and random forest, gradient
boosting and SVM are within one standard deviation. Overfitting check: random forest scores 0.82 PR-AUC on its own
training folds against 0.67 in CV, while logistic regression's gap is tiny (0.679 vs 0.674). The lasso penalty
(<code>l1_ratio = 1</code>) was selected and sets eight redundant coefficients exactly to zero.</p>

<h2><span class="num">6</span>Evaluation and model comparison</h2>
<p>For each tuned model we chose the <b>F1-maximising threshold on out-of-fold training predictions</b>, refitted on the full
training set, and scored the test set once (Table 5). The 95% intervals come from 2,000 bootstrap resamples of the test set.</p>
<div class="table-block"><div class="table-caption"><b>Table 5.</b> Test-set results (1,409 customers, 374 churners), sorted by PR-AUC.
Thr. = decision threshold chosen on training data.</div>{test_table}</div>
{figure("fig10_roc_pr_curves", "<b>Figure 10.</b> Test-set ROC and precision-recall curves; the five other models in grey.")}
<p>The five strongest models' curves nearly overlap (Figure 10). <b>Are the differences real?</b> A paired bootstrap scores both
models on the same resampled customers each time (Table 6). Logistic regression is <b>statistically indistinguishable from
gradient boosting and random forest</b>, significantly better than SVM and the contract rule, and borderline better than
k-NN, the decision tree and Naive Bayes.</p>
<div class="table-block"><div class="table-caption"><b>Table 6.</b> Paired bootstrap differences on the test set (logistic regression minus the other model).</div>{paired_table}</div>
{figure("fig11_calibration_confusion", "<b>Figure 11.</b> Left: calibration (predicted risk vs observed churn rate). Right: the final model's confusion matrix at its F1-optimal threshold.")}
<p><b>Calibration</b> (Figure 11, left). Logistic regression and gradient boosting follow the diagonal, so a predicted 40% means about
40% churn. Naive Bayes is badly over-confident (Brier 0.22): its independence assumption double-counts correlated evidence.
<b>Confusion matrix</b> (right): at the F1 threshold the final model catches {lr.recall:.0%} of churners, and {lr.precision:.0%}
of flagged customers really churn, 2.2× the base rate.</p>
<div class="callout"><p><b>Which metric matters most?</b> Missing a churner costs far more than a wasted offer, so <b>recall matters more than
precision, and accuracy is misleading</b> (predicting "no one churns" is 73.5% accurate). We use <b>PR-AUC (with ROC-AUC) to
choose the model</b>, because it measures how well the call list is ranked at every threshold. We use <b>expected campaign
profit to set the operating threshold</b> (Section 8), because it weighs false negatives and false positives by their real
cost.</p>
<p><b>Final model: L1-regularised logistic regression with log(1+tenure).</b> It has the best CV and test PR-AUC/ROC-AUC
and is statistically tied with the ensembles, so parsimony favours it. It has the smallest generalisation gap, the
best-calibrated probabilities (lowest Brier score), and full interpretability.</p></div>

<h2><span class="num">7</span>Interpretation</h2>
<p>The penalised model is built for prediction. To test <i>which factors are associated with churn when the others are held
constant</i>, we fitted a classical logistic regression (statsmodels) on a non-collinear design. MonthlyCharges and
TotalCharges were removed (explained by services and tenure; all VIF &lt; 3.3), and reference levels were set at the
lowest-risk groups. McFadden pseudo-R² = 0.29. Figure 13 shows:</p>
<ul>
<li><b>Contract:</b> month-to-month {odds_text("Contract_Month-to-month")} and one-year {odds_text("Contract_One year")} vs two-year.</li>
<li><b>Fibre optic:</b> {odds_text("InternetService_Fiber optic")} vs DSL, even after adjusting for contract and tenure.</li>
<li><b>Tenure:</b> each doubling of (1 + tenure in years) multiplies the odds by ≈0.40. The effect is strongest early on.</li>
<li><b>Electronic check:</b> {odds_text("PaymentMethod_Electronic check")} vs credit-card autopay; other methods do not differ significantly.</li>
<li><b>Protective add-ons:</b> online security {odds_text("OnlineSecurity")}, tech support {odds_text("TechSupport")}.
Streaming add-ons and multiple lines raise the odds (≈1.4–1.5): they make the bill bigger without making the customer stickier.</li>
<li><b>Senior citizen is not significant</b> ({odds_text("SeniorCitizen_Yes")}, p = {odds.loc["SeniorCitizen_Yes", "p_value"]:.2f}).
The raw 41% vs 24% gap is explained by what seniors buy (more fibre, month-to-month and electronic checks). <b>Gender has
no effect</b> ({odds_text("gender_Male")}).</li>
</ul>
{figure("fig13_odds_ratios", "<b>Figure 13.</b> Adjusted odds ratios with 95% CIs from an unpenalised statsmodels logistic regression on the training set (grey = not significant at 5%).", "w85")}
{figure("fig14_permutation_importance", "<b>Figure 14.</b> Permutation importance on the test set (drop in PR-AUC when a column is shuffled) for the final model and gradient boosting.", "w65")}
<p>Model-agnostic <b>permutation importance</b> (Figure 14) and <b>SHAP values</b> for gradient boosting (notebook, Figure 15) agree with
the coefficients: tenure, contract and internet type dominate, and demographics contribute ≈0. A linear model and a tree
ensemble reach the same ranking independently, so the conclusions are robust. The final model's lasso sets MonthlyCharges to
zero: <b>once the services are known, the bill carries no extra information</b>. A depth-3 tree (notebook, Figure 16) gives a
readable segment: <b>month-to-month + fibre + tenure ≤ 13 months → 71% churn</b>.</p>
<p><i>Caution:</i> these are associations, not causal effects. Customers who choose long contracts or tech support may
differ in unrecorded ways.</p>

<h2><span class="num">8</span>Practical recommendations</h2>
{figure("fig17_gains_lift", "<b>Figure 17.</b> Cumulative gains and churn rate by risk decile for the final model (test set).")}
<p><b>Risk scoring.</b> Sorted by predicted risk, the top decile churns at 77% (2.9× average), and the <b>top 30% of customers
contain 66% of all churners</b> (Figure 17). <b>Cost-based threshold.</b> We attached illustrative economics to the confusion matrix:
a $50 offer, a 30% chance that a contacted churner stays, and 12 months of revenue saved. The threshold that maximises
expected net value on <i>training</i> out-of-fold predictions is 0.24, lower than the F1 threshold (0.37) because a missed
churner costs more than a wasted offer.</p>
<div class="table-block"><div class="table-caption"><b>Table 7.</b> Retention-campaign strategies on the test set under the illustrative assumptions.</div>{strategy_table}</div>
<p>The model at the profit threshold earns <b>{money(profit.net_value)}</b> on the 1,409 test customers. That is
{profit.net_value / everyone.net_value:.1f}× the value of contacting everyone and {profit.net_value / rule.net_value - 1:.0%}
more than the month-to-month rule, while reaching {profit.share_of_churners_reached:.0%} of churners. A sensitivity analysis
(notebook, Figure 20) re-optimises the threshold for offer costs of $20–100 and success rates of 10–50%. The ranking stays the
same and only the cut-off moves, so the company can plug in its own numbers without retraining.</p>
<div class="table-block"><div class="table-caption"><b>Table 8.</b> Risk × value segmentation of test customers and the action for each segment.</div>{segment_table}</div>
<p><b>Recommended actions:</b></p>
<ol>
<li><b>Score all customers monthly</b> and work the list from the top, using the profit threshold or the budget-limited top-N.</li>
<li><b>Contract migration:</b> offer high-risk month-to-month customers a discounted one- or two-year plan or a price lock (the strongest lever).</li>
<li><b>First-year onboarding:</b> welcome calls and 30/60/90-day check-ins, because risk is concentrated in months 0–12.</li>
<li><b>Fix the fibre experience:</b> review fibre pricing and reliability, and bundle online security and tech support (≈30% lower odds) as a free trial.</li>
<li><b>Autopay incentive:</b> a one-time credit for electronic-check payers who switch to automatic payment.</li>
<li><b>Measure real uplift:</b> hold out a random 10–20% control group from each campaign to estimate the causal effect, then move to uplift modelling.</li>
</ol>
<p><b>Suitability for business use.</b> The model is suitable as a <b>decision-support tool</b>: it ranks well, is calibrated
and explains every score (the Streamlit demo shows the drivers and <i>what-if</i> levers for each customer). It still needs
validation on recent company data, monthly drift monitoring, periodic retraining and a human in the loop.</p>

<h2><span class="num">9</span>Limitations</h2>
<ul>
<li><b>Data:</b> a single snapshot of a fictional IBM sample, 7,043 customers, with no usage, complaints, support calls,
network quality or competitor prices. Results may not carry over to a real operator, and all strong models plateau at
ROC-AUC ≈ 0.85, which points to a limit in the information rather than the algorithm.</li>
<li><b>No time dimension:</b> the target ignores <i>when</i> customers leave. A survival model (e.g. Cox regression) would use
tenure as time-to-event.</li>
<li><b>Association ≠ causation</b>, and <b>risk ≠ persuadability</b>: the model does not estimate how a customer responds to an
offer.</li>
<li><b>Assumed economics:</b> the campaign values are only as good as the $50 / 30% / 12-month inputs.</li>
</ul>

<h2><span class="num">10</span>Ethical considerations</h2>
<div class="table-block"><div class="table-caption"><b>Table 9.</b> Error rates by group at the profit threshold (test set).</div>{fairness_table}</div>
<ul>
<li><b>Fairness:</b> gender and age are protected characteristics. Men and women are treated alike. Seniors are flagged
far more often, partly because of their real churn rate, but their false-positive rate is about double (Table 9).
<b>Removing all demographic features changes CV PR-AUC by only 0.0015</b>, so the company can drop them at almost no cost,
in line with data minimisation. Proxies can still encode age or income, so outcomes should be monitored by group.</li>
<li><b>Use of the score:</b> offering at-risk customers a <i>better</i> deal is low-harm. Using the score to raise prices for
customers predicted to be locked in, or to deny service, would be exploitative.</li>
<li><b>Loyalty penalty:</b> if only would-be churners get discounts, loyal customers pay more, so retention spending should be
balanced with loyalty rewards.</li>
<li><b>Privacy and transparency:</b> lawful processing (e.g. GDPR purpose limitation), clear notices, explainable decisions,
human oversight and periodic audits. Customers should not be manipulated with dark patterns when they try to cancel.</li>
</ul>

<h2><span class="num">11</span>Conclusion</h2>
<p>Churn in this telco is driven mainly by <b>contract flexibility, early tenure, fibre-optic service and payment friction</b>,
while security and support add-ons go with loyalty. After a leakage-free pipeline, a cross-validated feature ablation and a
comparison of imbalance strategies, seven tuned models were compared with paired statistical tests. The interpretable
<b>L1-logistic regression</b> was selected: it matched the best ensembles (test ROC-AUC {lr.roc_auc:.3f}) with better
calibration and transparent drivers. Used as a monthly risk score with a cost-based threshold, it would reach about 80% of
churners and earn {profit.net_value / everyone.net_value:.1f}× the value of an untargeted campaign. Its insights point to concrete actions: contract migration,
first-year onboarding, fibre quality and bundling, and autopay incentives. The control-group experiments and uplift modelling
should come next.</p>

<h2>References</h2>
<ol class="refs">
<li>BlastChar (2018). <i>Telco Customer Churn</i> [dataset], Kaggle. https://www.kaggle.com/datasets/blastchar/telco-customer-churn (IBM sample data).</li>
<li>James, G., Witten, D., Hastie, T., Tibshirani, R. (2021). <i>An Introduction to Statistical Learning</i>, 2nd ed. Springer.</li>
<li>Hastie, T., Tibshirani, R., Friedman, J. (2009). <i>The Elements of Statistical Learning</i>, 2nd ed. Springer.</li>
<li>Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. <i>JMLR</i> 12, 2825–2830.</li>
<li>Seabold, S., Perktold, J. (2010). statsmodels: Econometric and Statistical Modeling with Python. <i>Proc. 9th Python in Science Conf.</i></li>
<li>Chawla, N. V. et al. (2002). SMOTE: Synthetic Minority Over-sampling Technique. <i>JAIR</i> 16, 321–357.</li>
<li>Lundberg, S. M., Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions. <i>NeurIPS</i> 30.</li>
<li>Saito, T., Rehmsmeier, M. (2015). The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets. <i>PLOS ONE</i> 10(3).</li>
<li>Verbeke, W. et al. (2012). New insights into churn prediction in the telecommunication sector: A profit driven data mining approach. <i>European Journal of Operational Research</i> 218(1), 211–229.</li>
</ol>
</body></html>
"""


def find_chrome() -> str | None:
    for candidate in CHROME_CANDIDATES:
        path = shutil.which(candidate) or (candidate if Path(candidate).exists() else None)
        if path:
            return path
    return None


def main() -> None:
    HTML_PATH.write_text(build_html(), encoding="utf-8")
    print(f"Wrote {HTML_PATH.relative_to(ROOT)}")
    chrome = find_chrome()
    if chrome is None:
        print("Chrome/Chromium not found: open the HTML file in a browser and print it to PDF.")
        return
    subprocess.run(
        [chrome, "--headless", "--disable-gpu", "--no-pdf-header-footer", "--allow-file-access-from-files",
         f"--print-to-pdf={PDF_PATH}", HTML_PATH.as_uri()],
        check=True, capture_output=True,
    )
    print(f"Wrote {PDF_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
