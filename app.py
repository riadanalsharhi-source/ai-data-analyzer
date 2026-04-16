import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import mean_squared_error, accuracy_score

st.set_page_config(page_title="AI Data Analyzer", layout="wide")

st.title("📊 AI Data Analysis Tool")

# رفع الملف
uploaded_file = st.file_uploader("Upload your Excel file", type=["xlsx"])

if uploaded_file:
    df = pd.read_excel(uploaded_file)

    st.subheader("📌 Data Preview")
    st.write(df.head())

    # اختيار العمود الهدف
    target = st.selectbox("Select target column (what you want to predict)", df.columns)

    if target:
        X = df.drop(columns=[target])
        y = df[target]

        # معالجة القيم غير الرقمية
        X = pd.get_dummies(X)
        
        # حذف القيم الفارغة
        X = X.fillna(0)
        y = y.fillna(0)

        # تقسيم البيانات
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

        # تحديد نوع المشكلة
        if y.nunique() < 10:
            model = RandomForestClassifier()
            model.fit(X_train, y_train)
            preds = model.predict(X_test)
            score = accuracy_score(y_test, preds)

            st.subheader("🎯 Classification Result")
            st.write(f"Accuracy: {score:.2f}")

        else:
            model = RandomForestRegressor()
            model.fit(X_train, y_train)
            preds = model.predict(X_test)
            score = mean_squared_error(y_test, preds)

            st.subheader("📈 Regression Result")
            st.write(f"MSE: {score:.2f}")

        # رسم بسيط
        st.subheader("📊 Prediction vs Actual")
        fig, ax = plt.subplots()
        ax.scatter(y_test, preds)
        ax.set_xlabel("Actual")
        ax.set_ylabel("Predicted")
        st.pyplot(fig)

        # أهم الميزات
        st.subheader("🔥 Feature Importance")
        importances = model.feature_importances_
        feat_df = pd.DataFrame({
            "Feature": X.columns,
            "Importance": importances
        }).sort_values(by="Importance", ascending=False)

        st.write(feat_df.head(10))
