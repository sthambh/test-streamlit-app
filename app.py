import tensorflow as tf
import numpy as np
import pandas as pd
import streamlit as st
from tensorflow.keras.models import load_model
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
import pickle



## import all the pkl files and models
model = load_model('model.h5')

with open('label_encoder_gender.pkl', 'rb') as file:
  label_encoder_gender = pickle.load(file)

with open('onehot_encoder.pkl', 'rb') as file:
  onehot_encoder = pickle.load(file)

with open('scaler.pkl', 'rb') as file:
  scaler = pickle.load(file)

## Streamlit app
st.title('Churn Prediction App')

#User input
geography = st.selectbox('Geography', onehot_encoder.categories_[0])
gender = st.selectbox('Gender', label_encoder_gender.classes_)
age = st.slider('Age', 18, 92)
balance = st.number_input('Balance')
credit_score = st.number_input('Credit Score')
estimated_salary = st.number_input('Estimated Salary')
tenure = st.slider('Tenure', 0, 10)
num_of_products = st.slider('Number of Products', 0, 1)
has_credit_card = st.selectbox('Has Credit Card', [0, 1])
is_active_member = st.selectbox('Is Active Member', [0, 1])

#Prepare Input
input_data = pd.DataFrame({
    'CreditScore': [credit_score],
    'Gender': [label_encoder_gender.transform([gender])[0]],
    'Age': [age],
    'Tenure': [tenure],
    'Balance': [balance],
    'NumOfProducts': [num_of_products],
    'HasCrCard': [has_credit_card],
    'IsActiveMember': [is_active_member],
    'EstimatedSalary': [estimated_salary]
})

geo_encoded1 = onehot_encoder.transform([[geography]])
geo_encoded1_df = pd.DataFrame(geo_encoded1, columns=onehot_encoder.get_feature_names_out(['Geography']))

#Combine One hot encoded data with main data
input_data = pd.concat([input_data.reset_index(drop=True), geo_encoded1_df], axis=1)

input_data_scaled =scaler.transform(input_data)

#Prediction
prediction = model.predict(input_data_scaled)
prediction_proba = prediction[0][0]

if prediction_proba > 0.5:
  st.write("The customer may churn")
else:
  st.write("the customer may not churn")
