import streamlit as st
import joblib
import pandas as pd
import numpy as np
import os


st.write("""
    ## Pregnancy Risk Predictor
A machine learning tool that predicts pregnancy risk levels based on clinical health data.
""" 
)

@st.cache_resource
def load_rf_model():
    return joblib.load('pregnancy_model.pkl')
try:
    model = load_rf_model()
    st.success('Model set')
except Exception as e:
    st.error('Model not found')        ## To be sure model is seen
    model = None

## Interface
st.set_page_config(page_title='Pregnancy Risk Assesment')
with st.form('Patient Data'):
    st.write('Patient Metrics')
    ## Feilds
    Age = st.number_input('Age (years)', min_value=12, max_value=70, value=25)
    SystolicBP = st.number_input('SystolicBP', min_value=70, max_value=220)
    DiastolicBP = st.number_input('DiastolicBP', min_value=40, max_value=130)
    HeartRate = st.number_input('Heart rate', min_value=40, max_value=160)
    bs = st.slider('BS', min_value=3.0, max_value=25.0)
    BodyTemp = st.slider('Body Temperature(In Celcius)', min_value=35.0, max_value=41.0)

    submit_button = st.form_submit_button('Predict Risk Level')

## After submission
BodyTemp_F = (BodyTemp * 9/5) + 32  ## Form was in Celcuis, training data is in F so it needs to be converted 

if submit_button:
    input_data = np.array([[Age, SystolicBP, DiastolicBP, bs, BodyTemp_F, HeartRate]])

    try:
        raw_prediction = model.predict(input_data)
        st.success('Data passed into the model')
        st.write(f"Model Output '{raw_prediction[0]}'")

    except Exception as e:
        st.error(f"Prediction Failed: {e}")
        st.warning("Double check data features")





## Sidebar
# st.sidebar.title('User parameters')
# def user_features():
    ## xyz = st.sidebar.selectbox('Yes or No')
    ## blood_pressure = st.sidebar.slider('blood_pressure')
    # data = pd.read_csv(r"C:/Users/Desktop/dataset/pregnancy data.csv")
    # features =  pd.DataFrame(data, index=[0])
    # data.head
    # return features
