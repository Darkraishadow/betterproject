import streamlit as st
import pandas as pd
import numpy as np

st.write("# Better Decisions")

st.text_input("Career Interest?")

st.button("Create Summary of Career Path")

char = pd.DataFrame(
    np.random.randn(20,3), columns = ['A', 'B', 'C']
)
st.bar_chart(char)
st.line_chart(char)

# streamlit run /Users/daniel/betterproject/betterproject.py

