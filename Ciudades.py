import numpy as np
import streamlit as st
import pandas as pd

st.write(''' # ODS 11: Ciudades y comunidades sostenibles ''')

st.markdown("""
Esta aplicación utiliza **Machine Learning** para predecir la temperatura urbana
en función del porcentaje de áreas verdes, alineado con el **ODS 11**.
""")

st.sidebar.header("Parámetros Urbanos")

areas_verdes_input = st.sidebar.slider("Porcentaje de Áreas Verdes (%)", 2.0, 45.0, 20.0)

df = pd.read_csv('Ciudades_ODS11.csv', encoding='latin-1')

X = df[['Porcentaje_Areas_Verdes']]
y = df['Temperatura_Urbana_C']

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30, random_state=0)

LR = LinearRegression()
LR.fit(X_train, y_train)

b1 = LR.coef_
b0 = LR.intercept_
prediccion = b0 + b1[0] * areas_verdes_input

st.subheader('Temperatura urbana estimada')
st.write(f'La temperatura urbana estimada es: {prediccion:.2f} °C')

if prediccion < 28:
    st.success("Estado: Temperatura baja o controlada")
elif prediccion < 32:
    st.warning("Estado: Temperatura Moderada")
else:
    st.error("Estado: Alerta por Alta Temperatura Urbana")
