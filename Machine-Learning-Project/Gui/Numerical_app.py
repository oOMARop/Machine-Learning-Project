import joblib
import streamlit as st
import pandas as pd
from pathlib import Path


st.set_page_config(
    page_title="insurance part numerical",
    page_icon="🏥",
    layout="centered"
)



ROOT = Path(__file__).resolve().parent.parent

lin_reg_model_reloaded = joblib.load(
    ROOT / "Models" / "Numerical" / "lin_reg_insurance_model.pkl"
)

knn_model_reloaded = joblib.load(
    ROOT / "Models" / "Numerical" / "knn_insurance_model.pkl"
)

if "lin_reg" not in st.session_state:
    st.session_state.lin_reg = None

if "knn" not in st.session_state:
    st.session_state.knn = None


st.title("This is part numerical")

st.header("Please enter details")


col_age, col_sex = st.columns(2)

with col_age:
    age = st.number_input("The age", min_value=18, max_value=64, value=18, step=1)
    st.write("The age selected :", age)
with col_sex:
    sex = st.selectbox("Choose Gender", ["male", "female"])
    st.write("The gender selected :", sex)


col_bmi, col_region = st.columns(2)

with col_bmi:
    bmi = st.number_input("The Body Mass Index ", min_value=15.0, max_value=52.0, value=15.0, step=1.0)

    st.write("The Body Mass Index selected :", bmi)
with col_region:
    region = st.selectbox("Choose Region", ["southwest", "northwest","southeast", "northeast"])
    st.write("The Region selected :", region)

col_smoker, col_children = st.columns(2)

with col_smoker:
    smoker = st.selectbox("Choose Smoker", ["yes", "no"])
    st.write("The Smoker selected :", smoker)
with col_children:
    children = st.selectbox("Choose number children", [0, 1, 2, 3, 4, 5])
    st.write("The number children selected :", children)

details = pd.DataFrame([{
    "age": age,
    "sex": sex,
    "bmi": bmi,
    "children": children,
    "smoker": smoker,
    "region": region
}])

if details is not None:
    if st.button("Run models"):
        st.session_state.lin_reg = lin_reg_model_reloaded.predict(details)
        st.session_state.knn = knn_model_reloaded.predict(details)



st.divider()

st.caption("")


tab_lin_reg, tab_knn = st.tabs(["Liner Regression","KNN"])

with tab_lin_reg:
    if st.session_state.lin_reg is not None:
        st.write("Predicted value for linear regression ", st.session_state.lin_reg)
        st.success("Value received successfully")
    else:
        st.info("Click Run models to get prediction")

with tab_knn:
    if st.session_state.knn is not None:
        st.write("Predicted value for KNN ", st.session_state.knn)
        st.success("Value received successfully")
    else:
        st.info("Click Run models to get prediction")
