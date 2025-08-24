import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.cluster import KMeans

# Load dataset and model
df = pd.read_csv("../data/Telco-Customer-Churn.csv")
model = joblib.load("../models/churn_model.pkl")
feature_names = joblib.load("../models/feature_names.pkl")  

# Ensure numeric columns are correct
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
df["MonthlyCharges"] = pd.to_numeric(df["MonthlyCharges"], errors="coerce").fillna(0)

# Feature Engineering
df['EngagementScore'] = df['tenure'] * df['MonthlyCharges']

def tenure_bucket(tenure):
    if tenure <= 12: return 'Short'
    elif tenure <= 48: return 'Medium'
    else: return 'Long'
df['TenureBucket'] = df['tenure'].apply(tenure_bucket)

# Estimated Revenue
df["EstimatedRevenue"] = df["MonthlyCharges"] * df["tenure"]


# Sidebar Navigation

st.sidebar.title("📊 Customer Churn Dashboard")
page = st.sidebar.radio("Go to", [
    "Overview",
    "Churn Analysis",
    "Sales Trends",
    "Predict Churn",
    "Customer Segmentation",
    "Insights"
])

st.title("🚀 Customer Churn Prediction & Sales Dashboard")


# Page 1: Overview

if page == "Overview":
    st.subheader("Dataset Overview")
    st.write(df.head())
    st.write("Shape:", df.shape)
    st.write("Columns:", list(df.columns))


# Page 2: Churn Analysis

elif page == "Churn Analysis":
    st.subheader("Churn Distribution")
    churn_counts = df["Churn"].value_counts()
    st.bar_chart(churn_counts)

    st.subheader("Monthly Charges vs Churn")
    fig, ax = plt.subplots()
    sns.boxplot(x="Churn", y="MonthlyCharges", data=df, ax=ax)
    st.pyplot(fig)


# Page 3: Sales Trends

elif page == "Sales Trends":
    st.subheader("Revenue Trend by Tenure")
    revenue_by_tenure = df.groupby("tenure")["EstimatedRevenue"].sum()
    st.line_chart(revenue_by_tenure)

    st.subheader("Revenue Impact of Churn")
    revenue_churn = df.groupby("Churn")["EstimatedRevenue"].sum()
    st.bar_chart(revenue_churn)


# Page 4: Predict Churn

elif page == "Predict Churn":
    st.subheader("Customer Churn Prediction")

    # Collect numeric input
    tenure = st.slider("Tenure (Months)", 0, 72, 12)
    monthly_charges = st.number_input("Monthly Charges", 0.0, 200.0, 50.0)
    total_charges = st.number_input("Total Charges", 0.0, 10000.0, 600.0)

    # Collect categorical input
    gender = st.selectbox("Gender", ["Male", "Female"])
    senior_citizen = st.selectbox("Senior Citizen", ["Yes", "No"])
    partner = st.selectbox("Partner", ["Yes", "No"])
    dependents = st.selectbox("Dependents", ["Yes", "No"])
    phone_service = st.selectbox("Phone Service", ["Yes", "No"])
    multiple_lines = st.selectbox("Multiple Lines", ["No phone service", "No", "Yes"])
    internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
    online_security = st.selectbox("Online Security", ["No internet service", "No", "Yes"])
    online_backup = st.selectbox("Online Backup", ["No internet service", "No", "Yes"])
    device_protection = st.selectbox("Device Protection", ["No internet service", "No", "Yes"])
    tech_support = st.selectbox("Tech Support", ["No internet service", "No", "Yes"])
    streaming_tv = st.selectbox("Streaming TV", ["No internet service", "No", "Yes"])
    streaming_movies = st.selectbox("Streaming Movies", ["No internet service", "No", "Yes"])
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
    payment_method = st.selectbox("Payment Method", ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"])

    if st.button("Predict"):
        # Initialize input dictionary with all features
        input_dict = dict.fromkeys(feature_names, 0)

        # Numeric features
        input_dict['tenure'] = tenure
        input_dict['MonthlyCharges'] = monthly_charges
        input_dict['TotalCharges'] = total_charges

        # Categorical encoding (as integers, matching training)
        input_dict['gender'] = 1 if gender == "Male" else 0
        input_dict['SeniorCitizen'] = 1 if senior_citizen == "Yes" else 0
        input_dict['Partner'] = 1 if partner == "Yes" else 0
        input_dict['Dependents'] = 1 if dependents == "Yes" else 0
        input_dict['PhoneService'] = 1 if phone_service == "Yes" else 0
        input_dict['MultipleLines'] = 1 if multiple_lines == "Yes" else 0
        input_dict['InternetService'] = 1 if internet_service != "No" else 0
        input_dict['OnlineSecurity'] = 1 if online_security == "Yes" else 0
        input_dict['OnlineBackup'] = 1 if online_backup == "Yes" else 0
        input_dict['DeviceProtection'] = 1 if device_protection == "Yes" else 0
        input_dict['TechSupport'] = 1 if tech_support == "Yes" else 0
        input_dict['StreamingTV'] = 1 if streaming_tv == "Yes" else 0
        input_dict['StreamingMovies'] = 1 if streaming_movies == "Yes" else 0
        input_dict['Contract'] = {"Month-to-month":0, "One year":1, "Two year":2}[contract]
        input_dict['PaperlessBilling'] = 1 if paperless_billing == "Yes" else 0
        input_dict['PaymentMethod'] = {"Electronic check":0, "Mailed check":1, "Bank transfer (automatic)":2, "Credit card (automatic)":3}[payment_method]

        # Convert to DataFrame
        input_data = pd.DataFrame([input_dict])[feature_names].values

        # Prediction
        prediction = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0][1]

        if prediction > 0.5:
            st.error(f"⚠️ Customer is likely to CHURN (Probability: {probability:.2f})")
        else:
            st.success(f"✅ Customer is likely to STAY (Probability: {probability:.2f})")


# Page 5: Customer Segmentation

elif page == "Customer Segmentation":
    st.subheader("Customer Segmentation (KMeans)")

    features = df[['tenure','MonthlyCharges','TotalCharges','EngagementScore']]
    kmeans = KMeans(n_clusters=3, random_state=42)
    df['Segment'] = kmeans.fit_predict(features)

    df['ChurnNumeric'] = df['Churn'].map({'Yes':1, 'No':0})

    st.write("Segment Summary")
    segment_summary = df.groupby('Segment')[['EstimatedRevenue','ChurnNumeric']].mean()
    st.dataframe(segment_summary)

    # Download button
    csv = segment_summary.to_csv().encode('utf-8')
    st.download_button("Download Segment Summary", csv, "segment_summary.csv", "text/csv")

    # Scatter plot
    fig, ax = plt.subplots()
    scatter = ax.scatter(df['tenure'], df['MonthlyCharges'], c=df['Segment'], cmap='viridis')
    ax.set_xlabel("Tenure")
    ax.set_ylabel("Monthly Charges")
    ax.set_title("Customer Segments")
    st.pyplot(fig)


# Page 6: Insights

elif page == "Insights":
    st.subheader("Correlation Heatmap")
    fig, ax = plt.subplots(figsize=(10,6))
    numeric_df = df.select_dtypes(include=np.number)
    sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm", ax=ax)
    st.pyplot(fig)

    st.subheader("Feature Importance")
    if hasattr(model, "feature_importances_"):
        importance = model.feature_importances_
        feature_names_safe = feature_names[:len(importance)]
        importance_df = pd.DataFrame({
            "Feature": feature_names_safe,
            "Importance": importance
        }).sort_values(by="Importance", ascending=False)

        fig, ax = plt.subplots()
        sns.barplot(x="Importance", y="Feature", data=importance_df, ax=ax, palette="viridis")
        st.pyplot(fig)
    else:
        st.warning("Feature importance not available for this model.")
