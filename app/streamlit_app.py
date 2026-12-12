"""Churn risk demo: score one customer, rank the customer base and simulate a retention campaign.

Run from the project root (after executing the notebook, which saves the model):
    streamlit run app/streamlit_app.py
"""

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from churn import config
from churn import evaluation as ev
from churn import plots
from churn.data import EXPECTED_COLUMNS, clean, load_clean, split_features_target, train_test_split_stratified
from churn.interpret import explain_customer, readable

MODEL_PATH = config.MODELS_DIR / "final_model.joblib"

st.set_page_config(page_title="Churn risk scoring", layout="wide")
plots.set_style()


@st.cache_resource
def load_bundle() -> dict:
    if not MODEL_PATH.exists():
        st.error(f"Model file {MODEL_PATH} not found. Run notebooks/churn_prediction.ipynb first; it saves the model.")
        st.stop()
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_test_customers() -> pd.DataFrame:
    """The held-out test customers: the model never saw them during training."""
    _, test = train_test_split_stratified(load_clean())
    return test


bundle = load_bundle()
pipeline = bundle["pipeline"]
test_customers = load_test_customers()

# ---------------------------------------------------------------- sidebar
st.sidebar.header("Campaign assumptions")
st.sidebar.caption("Illustrative defaults: replace them with the company's real numbers.")
offer_cost = st.sidebar.slider("Offer cost per contacted customer ($)", 5, 150, int(bundle["assumptions"].offer_cost), step=5)
success_rate = st.sidebar.slider("Share of contacted churners who stay", 0.05, 0.80, float(bundle["assumptions"].success_rate), step=0.05)
horizon = st.sidebar.slider("Months of revenue saved per retained customer", 3, 36, int(bundle["assumptions"].horizon_months))
assumptions = ev.CampaignAssumptions(offer_cost=offer_cost, success_rate=success_rate, horizon_months=horizon)


@st.cache_data
def profit_threshold(offer_cost: float, success_rate: float, horizon: int) -> float:
    """Profit-optimal threshold, chosen on the training out-of-fold predictions stored with the model."""
    a = ev.CampaignAssumptions(offer_cost=offer_cost, success_rate=success_rate, horizon_months=horizon)
    return ev.best_profit_threshold(bundle["y_train"], bundle["oof_proba"], bundle["monthly_charges_train"], a)


threshold = profit_threshold(offer_cost, success_rate, horizon)
st.sidebar.metric("Decision threshold", f"{threshold:.2f}", help="Contact a customer if predicted churn risk ≥ this value")
st.sidebar.divider()
st.sidebar.caption(
    f"Model: {bundle['model_name']} · test ROC-AUC {bundle['test_metrics']['roc_auc']:.3f} · "
    f"PR-AUC {bundle['test_metrics']['pr_auc']:.3f}"
)


def risk_tier(p: float) -> str:
    if p >= 0.5:
        return "High"
    if p >= threshold:
        return "Medium"
    return "Low"


def expected_value_of_contact(p: float, monthly_charges: float) -> float:
    """Expected gain from contacting this customer: P(churn) x success rate x revenue saved - offer cost."""
    return p * success_rate * horizon * monthly_charges - offer_cost


st.title("Customer churn risk scoring")
st.caption("Telco Customer Churn (Kaggle) · L1-regularised logistic regression · for decision support, not automatic decisions")

tab_customer, tab_base, tab_campaign, tab_about = st.tabs(
    ["Score a customer", "Rank the customer base", "Campaign simulator", "About the model"]
)

# ---------------------------------------------------------------- tab 1: one customer
with tab_customer:
    ids = test_customers.sort_values(config.ID_COLUMN)[config.ID_COLUMN].tolist()
    chosen = st.selectbox("Start from a test customer (then edit any field)", ids, index=0)
    base = test_customers.set_index(config.ID_COLUMN).loc[chosen]

    def pick(label: str, options: list[str], column: str, container):
        return container.selectbox(label, options, index=options.index(base[column]))

    left, middle, right = st.columns(3)
    left.subheader("Profile")
    gender = pick("Gender", ["Female", "Male"], "gender", left)
    senior = pick("Senior citizen", ["No", "Yes"], "SeniorCitizen", left)
    partner = pick("Partner", ["No", "Yes"], "Partner", left)
    dependents = pick("Dependents", ["No", "Yes"], "Dependents", left)
    tenure = left.slider("Tenure (months)", 0, 72, int(base["tenure"]))

    middle.subheader("Services")
    phone = pick("Phone service", ["No", "Yes"], "PhoneService", middle)
    internet = pick("Internet service", ["DSL", "Fiber optic", "No"], "InternetService", middle)
    addon_values = {}
    for column, label in [("MultipleLines", "Multiple lines"), ("OnlineSecurity", "Online security"),
                          ("OnlineBackup", "Online backup"), ("DeviceProtection", "Device protection"),
                          ("TechSupport", "Tech support"), ("StreamingTV", "Streaming TV"), ("StreamingMovies", "Streaming movies")]:
        no_service = "No phone service" if column == "MultipleLines" else "No internet service"
        available = phone == "Yes" if column == "MultipleLines" else internet != "No"
        if available:
            current = base[column] if base[column] in ("Yes", "No") else "No"
            addon_values[column] = middle.selectbox(label, ["No", "Yes"], index=["No", "Yes"].index(current))
        else:
            addon_values[column] = no_service

    right.subheader("Contract and billing")
    contract = pick("Contract", ["Month-to-month", "One year", "Two year"], "Contract", right)
    paperless = pick("Paperless billing", ["No", "Yes"], "PaperlessBilling", right)
    payment = pick("Payment method", ["Electronic check", "Mailed check", "Bank transfer (automatic)",
                                      "Credit card (automatic)"], "PaymentMethod", right)
    monthly = right.number_input("Monthly charges ($)", 0.0, 200.0, float(base["MonthlyCharges"]), step=1.0)
    total = right.number_input("Total charges ($)", 0.0, 10000.0, float(base["TotalCharges"]), step=10.0)

    customer = pd.DataFrame([{
        "gender": gender, "SeniorCitizen": senior, "Partner": partner, "Dependents": dependents, "tenure": tenure,
        "PhoneService": phone, "InternetService": internet, **addon_values, "Contract": contract,
        "PaperlessBilling": paperless, "PaymentMethod": payment, "MonthlyCharges": monthly, "TotalCharges": total,
    }])[config.FEATURE_COLUMNS]

    risk = float(pipeline.predict_proba(customer)[0, 1])
    value = expected_value_of_contact(risk, monthly)
    st.divider()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Predicted churn risk", f"{risk:.0%}")
    c2.metric("Risk tier", risk_tier(risk))
    c3.metric("Expected value of an offer", f"${value:,.0f}")
    c4.metric("Recommendation", "Contact" if risk >= threshold else "No action")
    if chosen and base[config.TARGET] in (0, 1):
        st.caption(f"Customer {chosen} in the data: {'churned' if base[config.TARGET] == 1 else 'stayed'} "
                   "(only meaningful if the fields above are unchanged).")

    explain_col, whatif_col = st.columns(2)
    with explain_col:
        st.subheader("Why this score?")
        explanation = explain_customer(pipeline, customer, bundle["feature_means"], top=8).sort_values("contribution")
        fig, ax = plt.subplots(figsize=(6, 3.6))
        colours = [plots.ORANGE if c > 0 else plots.BLUE for c in explanation["contribution"]]
        ax.barh(explanation["feature"].map(readable), explanation["contribution"], color=colours, height=0.6)
        ax.axvline(0, color=plots.INK_2, linewidth=1)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("Contribution to log-odds vs the average customer")
        st.pyplot(fig)
        st.caption("Orange raises churn risk, blue lowers it, compared with an average training customer.")

    with whatif_col:
        st.subheader("What-if: retention levers")
        scenarios = {
            "Switch to a one-year contract": {"Contract": "One year"},
            "Switch to a two-year contract": {"Contract": "Two year"},
            "Move to credit-card autopay": {"PaymentMethod": "Credit card (automatic)"},
        }
        if internet != "No":
            scenarios["Add tech support"] = {"TechSupport": "Yes"}
            scenarios["Add online security"] = {"OnlineSecurity": "Yes"}
            scenarios["Tech support + online security + one-year contract"] = {
                "TechSupport": "Yes", "OnlineSecurity": "Yes", "Contract": "One year"}
        rows = []
        for name, changes in scenarios.items():
            if all(customer.iloc[0][k] == v for k, v in changes.items()):
                continue
            changed = customer.assign(**changes)
            new_risk = float(pipeline.predict_proba(changed)[0, 1])
            rows.append({"scenario": name, "new risk": new_risk, "change (points)": (new_risk - risk) * 100})
        if rows:
            st.dataframe(pd.DataFrame(rows).style.format({"new risk": "{:.0%}", "change (points)": "{:+.1f}"}),
                         hide_index=True, width="stretch")
        st.caption("These are model associations, not proven causal effects. Test offers with a control group before scaling them.")

# ---------------------------------------------------------------- tab 2: customer base
with tab_base:
    st.write("Held-out **test customers** (1,409), ranked by predicted churn risk. Upload a CSV with the same columns "
             "as the Kaggle file to score other customers.")
    upload = st.file_uploader("Optional: customers to score (CSV)", type="csv")
    if upload is not None:
        uploaded = pd.read_csv(upload)
        has_labels = config.TARGET in uploaded.columns
        if not has_labels:
            uploaded[config.TARGET] = "No"  # clean() expects a target column; it is not used for scoring
        missing = sorted(set(EXPECTED_COLUMNS) - set(uploaded.columns))
        if missing:
            st.error(f"The uploaded file is missing columns: {', '.join(missing)}")
            st.stop()
        try:
            base_frame = clean(uploaded)
        except ValueError as exc:
            st.error(f"Could not clean the uploaded file: {exc}")
            st.stop()
    else:
        base_frame = test_customers
        has_labels = True

    X_base, y_base = split_features_target(base_frame)
    proba = pipeline.predict_proba(X_base)[:, 1]
    ranked = pd.DataFrame({
        "customerID": base_frame[config.ID_COLUMN],
        "churn_risk": proba,
        "tier": [risk_tier(p) for p in proba],
        "expected_value_of_offer": [expected_value_of_contact(p, m) for p, m in zip(proba, X_base["MonthlyCharges"])],
        "contact": proba >= threshold,
        "tenure": X_base["tenure"],
        "Contract": X_base["Contract"],
        "InternetService": X_base["InternetService"],
        "PaymentMethod": X_base["PaymentMethod"],
        "MonthlyCharges": X_base["MonthlyCharges"],
    })
    if has_labels:
        ranked["actually_churned"] = y_base.to_numpy().astype(bool)
    ranked = ranked.sort_values("churn_risk", ascending=False).reset_index(drop=True)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Customers", f"{len(ranked):,}")
    m2.metric("To contact", f"{ranked['contact'].sum():,}", f"{ranked['contact'].mean():.0%} of base", delta_color="off")
    m3.metric("Mean predicted risk", f"{ranked['churn_risk'].mean():.1%}")
    if has_labels:
        value = ev.campaign_value(y_base.to_numpy(), proba >= threshold, X_base["MonthlyCharges"].to_numpy(), assumptions)
        m4.metric("Campaign net value (test set)", f"${value['net_value']:,.0f}",
                  f"{value['churners_reached']} of {value['churners_total']} churners reached", delta_color="off")

    st.dataframe(
        ranked,
        hide_index=True,
        width="stretch",
        height=420,
        column_config={
            "churn_risk": st.column_config.ProgressColumn("churn risk", format="percent", min_value=0.0, max_value=1.0),
            "expected_value_of_offer": st.column_config.NumberColumn("expected value of offer", format="dollar"),
            "MonthlyCharges": st.column_config.NumberColumn(format="dollar"),
        },
    )
    st.download_button("Download the ranked list (CSV)", ranked.to_csv(index=False), "churn_risk_ranking.csv", "text/csv")

# ---------------------------------------------------------------- tab 3: campaign simulator
with tab_campaign:
    st.write("How the campaign's net value on the test customers changes with the decision threshold, under the "
             "assumptions in the sidebar. The marked threshold was chosen on **training** data only.")
    X_test, y_test = split_features_target(test_customers)
    test_proba = pipeline.predict_proba(X_test)[:, 1]
    curve = ev.profit_curve(y_test, test_proba, X_test["MonthlyCharges"].to_numpy(), assumptions)
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.plot(curve["threshold"], curve["net_value"] / 1000, color=plots.BLUE)
    ax.axhline(0, color=plots.INK_2, linewidth=1)
    plots.reference_line(ax, threshold, f"chosen threshold {threshold:.2f}")
    ax.set(xlabel="Decision threshold (contact if risk ≥ threshold)", ylabel="Net value on test set ($k)")
    st.pyplot(fig)

    at_threshold = ev.campaign_value(y_test, test_proba >= threshold, X_test["MonthlyCharges"].to_numpy(), assumptions)
    everyone = ev.campaign_value(y_test, np.ones(len(y_test), bool), X_test["MonthlyCharges"].to_numpy(), assumptions)
    rule = ev.campaign_value(y_test, (X_test["Contract"] == "Month-to-month").to_numpy(),
                             X_test["MonthlyCharges"].to_numpy(), assumptions)
    comparison = pd.DataFrame([
        {"strategy": f"Model (threshold {threshold:.2f})", **at_threshold},
        {"strategy": "Rule: all month-to-month customers", **rule},
        {"strategy": "Contact everyone", **everyone},
    ]).set_index("strategy")
    st.dataframe(comparison.style.format({"campaign_cost": "${:,.0f}", "expected_revenue_saved": "${:,.0f}",
                                          "net_value": "${:,.0f}"}), width="stretch")

# ---------------------------------------------------------------- tab 4: about
with tab_about:
    metrics = bundle["test_metrics"]
    st.markdown(f"""
**Model.** {bundle['model_name']}: L1-regularised, with log(1 + tenure) and add-on services as 0/1 features. It was
selected from seven tuned models (5-fold CV, PR-AUC). It was statistically tied with gradient boosting and random
forest, had the best calibration, and is fully interpretable.

**Held-out test performance** (F1 threshold {bundle['f1_threshold']:.2f}): ROC-AUC {metrics['roc_auc']:.3f},
PR-AUC {metrics['pr_auc']:.3f}, recall {metrics['recall']:.2f}, precision {metrics['precision']:.2f},
F1 {metrics['f1']:.2f}.

**Main churn drivers.** Month-to-month contract, short tenure, fibre-optic internet, electronic-check payment, and no
online-security or tech-support add-on.

**Use responsibly.** Scores support retention offers; they must not be used to deny service or raise prices. The
economics in the sidebar are assumptions. Measure real uplift with a randomised control group. Gender and age add
almost no accuracy and can be removed.
""")
    figure = config.FIGURES_DIR / "fig12_final_model_coefficients.png"
    if figure.exists():
        st.image(str(figure), caption="Coefficients of the final model")
