import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder

# Load Titanic dataset
df = pd.read_csv("train.csv")

# Preprocessing
df = df[["Survived", "Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]]
df["Age"].fillna(df["Age"].median(), inplace=True)
df["Embarked"].fillna(df["Embarked"].mode()[0], inplace=True)

le_sex = LabelEncoder()
df["Sex"] = le_sex.fit_transform(df["Sex"])

le_embarked = LabelEncoder()
df["Embarked"] = le_embarked.fit_transform(df["Embarked"])

X = df.drop("Survived", axis=1)
y = df["Survived"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LogisticRegression(max_iter=500)
model.fit(X_train, y_train)

# Streamlit UI
st.title("🚢 Titanic Survival Prediction")
st.write("Enter passenger details to predict survival:")

pclass = st.selectbox("Passenger Class (1 = 1st, 2 = 2nd, 3 = 3rd)", [1, 2, 3])
sex = st.radio("Sex", ["male", "female"])
age = st.slider("Age", 0, 80, 25)
sibsp = st.slider("Number of siblings/spouses aboard", 0, 8, 0)
parch = st.slider("Number of parents/children aboard", 0, 6, 0)
fare = st.number_input("Ticket Fare", min_value=0.0, value=32.0)
embarked = st.selectbox("Port of Embarkation", le_embarked.classes_)

# Convert inputs
sex_val = le_sex.transform([sex])[0]
embarked_val = le_embarked.transform([embarked])[0]

input_data = np.array([[pclass, sex_val, age, sibsp, parch, fare, embarked_val]])

# Prediction
if st.button("Predict Survival"):
    prediction = model.predict(input_data)[0]
    if prediction == 1:
        st.success("🎉 The passenger is likely to Survive!")
    else:
        st.error("☠️ The passenger is likely Not to Survive.")
