import streamlit as st
import pandas as pd
import joblib

# Page configuration
st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide"
)

# Load trained model bundle
@st.cache_resource
def load_model():
    return joblib.load("fraud_detection_bundle.pkl")

bundle = load_model()

model = bundle["model"]
scaler = bundle["scaler"]
feature_columns = bundle["feature_columns"]

# Application title
st.title("💳 Credit Card Fraud Detection")
st.write(
    "Upload transaction records or enter a single transaction to identify "
    "potentially fraudulent credit card transactions."
)

st.info(
    "This application uses a trained Random Forest model to provide predictions "
    "for uploaded or manually entered transactions."
)

tab_batch, tab_realtime = st.tabs(
    ["📁 Batch Prediction (CSV Upload)", "⚡ Single Transaction Prediction (Demo)"]
)

# ------------------------------------------------------------
# Tab 1: Batch Prediction from CSV Upload
# ------------------------------------------------------------
with tab_batch:
    uploaded_file = st.file_uploader(
        "Upload Transaction CSV File",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:
            data = pd.read_csv(uploaded_file)

            # Preserve actual labels if available
            actual_labels = None

            if "Class" in data.columns:
                actual_labels = data["Class"].copy()
                data = data.drop(columns=["Class"])

            # Validate required features
            missing_columns = [
                col for col in feature_columns
                if col not in data.columns
            ]

            if missing_columns:
                st.error(
                    f"Missing required columns: {missing_columns}"
                )

            else:
                # Arrange columns in training order
                X = data[feature_columns]

                if X.isnull().any().any():
                    st.error("The uploaded data contains missing values.")

                elif not all(
                    pd.api.types.is_numeric_dtype(X[col])
                    for col in feature_columns
                ):
                    st.error("All transaction features must be numeric.")

                else:
                    # Scale transaction data
                    X_scaled = scaler.transform(X)

                    # Predict transactions
                    predictions = model.predict(X_scaled)
                    probabilities = model.predict_proba(X_scaled)[:, 1]

                    # Create results
                    results = data.copy()

                    # Add actual class labels to results if available
                    if actual_labels is not None:
                        results.insert(0, "Actual Class", actual_labels.to_numpy())

                    results["Prediction"] = [
                        "Suspicious / Potential Fraud"
                        if pred == 1 else "Likely Genuine"
                        for pred in predictions
                    ]

                    results["Fraud Probability (%)"] = (
                        probabilities * 100
                    ).round(2)

                    # Display summary
                    fraud_count = int((predictions == 1).sum())
                    genuine_count = int((predictions == 0).sum())

                    st.subheader("Prediction Summary")

                    col1, col2, col3 = st.columns(3)

                    col1.metric("📊 Total Transactions", len(results))
                    col2.metric("✅ Genuine Transactions", genuine_count)
                    col3.metric("🚨 Suspicious Transactions", fraud_count)

                    # Display results
                    st.subheader("Transaction Prediction Results")

                    st.dataframe(
                        results,
                        use_container_width=True
                    )

                    # Download results
                    csv = results.to_csv(index=False).encode("utf-8")

                    st.download_button(
                        label="Download Prediction Results",
                        data=csv,
                        file_name="fraud_detection_results.csv",
                        mime="text/csv"
                    )

        except Exception as e:
            st.error(f"An error occurred: {e}")

# ------------------------------------------------------------
# Tab 2: Single Transaction Prediction (Demonstration)
# ------------------------------------------------------------
with tab_realtime:
    st.subheader("Single Transaction Prediction (Demonstration)")
    st.warning(
        "This tab demonstrates transaction-level prediction for a manually "
        "entered transaction. It is not connected to a live bank or payment "
        "system and does not process real payments in real time."
    )
    st.write(
        "Enter the transaction details below and click **Check Transaction** "
        "to get an instant prediction from the trained model."
    )

    with st.form("single_transaction_form"):
        col_time, col_amount = st.columns(2)

        time_value = col_time.number_input(
            "Time (seconds since first transaction)",
            min_value=0.0,
            value=0.0,
            step=1.0,
            format="%.2f"
        )

        amount_value = col_amount.number_input(
            "Transaction Amount",
            min_value=0.0,
            value=0.0,
            step=1.0,
            format="%.2f"
        )

        with st.expander("PCA Features (V1 – V28)", expanded=False):
            st.caption(
                "V1–V28 are anonymized PCA features, so their actual values "
                "are generally not known to end users. The default 0.0 values "
                "are for testing the interface only and do not represent a "
                "realistic transaction. In a production system, these values "
                "would come from the payment processor's feature pipeline."
            )

            v_values = {}
            v_cols = st.columns(4)

            for i in range(1, 29):
                with v_cols[(i - 1) % 4]:
                    v_values[f"V{i}"] = st.number_input(
                        f"V{i}",
                        value=0.0,
                        format="%.6f",
                        key=f"single_tx_v{i}"
                    )

        threshold = st.slider(
            "Fraud probability threshold",
            min_value=0.0,
            max_value=1.0,
            value=0.5,
            step=0.05,
            help=(
                "Transactions with fraud probability at or above this "
                "threshold are flagged as suspicious."
            )
        )

        submitted = st.form_submit_button("🔍 Check Transaction")

    if submitted:
        try:
            input_data = {
                "Time": time_value,
                "Amount": amount_value
            }
            input_data.update(v_values)

            transaction = pd.DataFrame([input_data])[feature_columns]
            transaction_scaled = scaler.transform(transaction)

            probability = float(
                model.predict_proba(transaction_scaled)[0, 1]
            )
            is_fraud = probability >= threshold

            st.subheader("Prediction Result (Demo)")

            res_col1, res_col2 = st.columns(2)
            res_col1.metric(
                "Fraud Probability",
                f"{probability * 100:.2f}%"
            )
            res_col2.metric(
                "Threshold",
                f"{threshold * 100:.0f}%"
            )

            if is_fraud:
                st.error(
                    f"🚨 **Suspicious / Potential Fraud** — this transaction "
                    f"has a {probability * 100:.2f}% fraud probability, which "
                    f"meets or exceeds the {threshold * 100:.0f}% threshold."
                )
            else:
                st.success(
                    f"✅ **Likely Genuine** — this transaction has a "
                    f"{probability * 100:.2f}% fraud probability, which is "
                    f"below the {threshold * 100:.0f}% threshold."
                )

        except Exception as e:
            st.error(f"An error occurred: {e}")
