import streamlit as st
import joblib
import numpy as np

# Load model
model = joblib.load("model.pkl")

st.title("Heart Disease Prediction App")
st.write("Enter patient details below:")

# Create input fields for each feature
col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", min_value=1, max_value=120, value=50)
    sex = st.selectbox("Sex", options=[("Female", 0), ("Male", 1)], format_func=lambda x: x[0])
    cp = st.selectbox("Chest Pain Type", options=[
        ("Typical angina", 0),
        ("Atypical angina", 1),
        ("Non-anginal pain", 2),
        ("Asymptomatic", 3)
    ], format_func=lambda x: x[0])
    trestbps = st.number_input("Resting Blood Pressure (mm Hg)", min_value=80, max_value=250, value=120)
    chol = st.number_input("Serum Cholesterol (mg/dl)", min_value=100, max_value=600, value=200)
    fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", options=[("No", 0), ("Yes", 1)], format_func=lambda x: x[0])

with col2:
    restecg = st.selectbox("Resting ECG Results", options=[
        ("Normal", 0),
        ("ST-T wave abnormality", 1),
        ("Left ventricular hypertrophy", 2)
    ], format_func=lambda x: x[0])
    thalach = st.number_input("Maximum Heart Rate Achieved", min_value=70, max_value=220, value=150)
    exang = st.selectbox("Exercise Induced Angina", options=[("No", 0), ("Yes", 1)], format_func=lambda x: x[0])
    oldpeak = st.number_input("ST Depression Induced by Exercise", min_value=0.0, max_value=7.0, value=1.0, step=0.1)
    slope = st.selectbox("Slope of Peak Exercise ST Segment", options=[
        ("Upsloping", 0),
        ("Flat", 1),
        ("Downsloping", 2)
    ], format_func=lambda x: x[0])
    ca = st.selectbox("Number of Major Vessels Colored by Fluoroscopy", options=[0, 1, 2, 3, 4])
    thal = st.selectbox("Thalassemia", options=[
        ("Normal", 1),
        ("Fixed defect", 2),
        ("Reversible defect", 3)
    ], format_func=lambda x: x[0])

# Convert inputs to numerical values
sex = sex[1]
cp = cp[1]
fbs = fbs[1]
restecg = restecg[1]
exang = exang[1]
slope = slope[1]
thal = thal[1]

# Prediction
if st.button("Predict"):
    # Create the input tuple
    input_data = (
        age, sex, cp, trestbps, chol, fbs, restecg,
        thalach, exang, oldpeak, slope, ca, thal
    )
    
    # Convert to numpy array and reshape
    input_array = np.asarray(input_data).reshape(1, -1)
    
    # Predict
    prediction = model.predict(input_array)[0]
    proba = model.predict_proba(input_array)[0]
    
    # Display results
    st.subheader("Prediction Results")
    st.write(f"Input data as tuple: {input_data}")
    
    if prediction == 1:
        st.error(f"High risk of heart disease ({proba[1]*100:.1f}% probability)")
    else:
        st.success(f"Low risk of heart disease ({proba[0]*100:.1f}% probability)")
    
    # Show detailed probabilities
    st.write("\n**Probability Breakdown:**")
    st.write(f"- No heart disease: {proba[0]*100:.1f}%")
    st.write(f"- Heart disease present: {proba[1]*100:.1f}%")