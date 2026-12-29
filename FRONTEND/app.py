
import streamlit as st
import requests

st.set_page_config(
    page_title="Loan Risk Prediction",
    page_icon="📊",
    layout="wide"
)

API_URL = "http://127.0.0.1:8000/predict"

st.title("📊 Intelligent Loan Risk Prediction System")
st.write("Educational machine-learning prediction demo.")

st.divider()

st.subheader("Enter Applicant Details")

with st.form("loan_form"):

    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Age", min_value=18, max_value=120, value=25)
        gender = st.selectbox("Gender", ["male", "female"])
        education = st.selectbox(
            "Education",
            ["High School", "Bachelor", "Master", "Associate", "Doctorate"]
        )
        income = st.number_input("Annual Income", min_value=1, value=50000)
        experience = st.number_input("Employment Experience", min_value=0, value=2)
        ownership = st.selectbox(
            "Home Ownership",
            ["RENT", "OWN", "MORTGAGE", "OTHER"]
        )

    with col2:
        loan_amount = st.number_input("Loan Amount", min_value=1, value=10000)
        intent = st.selectbox(
            "Loan Intent",
            ["PERSONAL", "EDUCATION", "MEDICAL", "VENTURE",
             "HOMEIMPROVEMENT", "DEBTCONSOLIDATION"]
        )
        interest_rate = st.number_input(
            "Interest Rate (%)", min_value=0.0, value=10.5
        )
        loan_percent = st.number_input(
            "Loan Percent of Income",
            min_value=0.0,
            value=0.2
        )
        credit_history = st.number_input(
            "Credit History Length",
            min_value=0.0,
            value=3.0
        )
        credit_score = st.number_input(
            "Credit Score", min_value=300, max_value=850, value=680
        )
        previous_defaults = st.selectbox(
            "Previous Loan Defaults",
            ["No", "Yes"]
        )

    submitted = st.form_submit_button("Predict")

if submitted:

    payload = {
        "person_age": age,
        "person_gender": gender,
        "person_education": education,
        "person_income": income,
        "person_emp_exp": experience,
        "person_home_ownership": ownership,
        "loan_amnt": loan_amount,
        "loan_intent": intent,
        "loan_int_rate": interest_rate,
        "loan_percent_income": loan_percent,
        "cb_person_cred_hist_length": credit_history,
        "credit_score": credit_score,
        "previous_loan_defaults_on_file": previous_defaults
    }

    try:
        with st.spinner("Generating prediction..."):
            response = requests.post(
                API_URL,
                json=payload,
                timeout=30
            )

        if response.status_code == 200:
            result = response.json()

            prediction = result["predicted_class"]
            probability = result["class_1_probability"]

            st.subheader("Prediction Results")

            if prediction == 0:
                st.success("Predicted Class: 0")
            else:
                st.warning("Predicted Class: 1")

            st.metric("Class 1 Probability", f"{probability * 100:.2f}%")
            st.progress(probability)

            st.caption(
                "This model predicts the dataset's target class. "
                "It does not make an actual loan approval decision."
            )
        else:
            st.error(f"API returned status {response.status_code}: {response.text}")

    except requests.exceptions.RequestException as error:
        st.error(f"Could not connect to FastAPI: {error}")
