
import streamlit as st
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression

# Page title
st.title("Student Performance Prediction")
st.write("Predict student performance using Logistic Regression")

# Load dataset
df = pd.read_csv("StudentPerformanceFactors.csv")

# Create target variable
median_score = df["Exam_Score"].median()
df["Pass_Fail"] = (df["Exam_Score"] >= median_score).astype(int)

# Select features and target
X = df.drop(columns=["Exam_Score", "Pass_Fail"])
y = df["Pass_Fail"]

# Separate numerical and categorical columns
numerical_features = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object"]
).columns.tolist()

# Numerical preprocessing
numerical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Categorical preprocessing
categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

# Combine preprocessing
preprocessor = ColumnTransformer(transformers=[
    ("num", numerical_transformer, numerical_features),
    ("cat", categorical_transformer, categorical_features)
])

# Create model
model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000))
])

# Train model
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model.fit(X_train, y_train)

# Student input form
st.subheader("Enter Student Details")

with st.form("student_form"):

    student_data = {}

    for column in X.columns:

        if column in numerical_features:
            default = float(X[column].median())

            if pd.api.types.is_integer_dtype(X[column]):
                student_data[column] = st.number_input(
                    column,
                    value=int(default),
                    step=1
                )
            else:
                student_data[column] = st.number_input(
                    column,
                    value=default
                )

        else:
            options = sorted(X[column].dropna().unique().tolist())

            student_data[column] = st.selectbox(
                column,
                options
            )

    submitted = st.form_submit_button("Predict Performance")

# Prediction
if submitted:

    new_student = pd.DataFrame([student_data])

    prediction = model.predict(new_student)[0]
    probability = model.predict_proba(new_student)[0][1]

    st.subheader("Prediction Result")

    if prediction == 1:
        st.success("PASS / HIGHER PERFORMANCE")
    else:
        st.error("FAIL / LOWER PERFORMANCE")

    st.write(
        "Probability of Pass:",
        round(probability * 100, 2),
        "%"
    )
