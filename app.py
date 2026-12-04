import streamlit as st
import pandas as pd
import os

st.title("Nano CIM Simulation Results Dashboard")

if os.path.exists("results/pim_sweep.csv"):
    df_pim = pd.read_csv("results/pim_sweep.csv")
    st.header("ADC Sweep & Retention Drift")
    st.dataframe(df_pim)
else:
    st.warning("Please run the C++ simulation first to generate results.")

if os.path.exists("results/class_vulnerability.csv"):
    df_cls = pd.read_csv("results/class_vulnerability.csv")
    st.header("Class Vulnerability under Stress")
    st.dataframe(df_cls)
