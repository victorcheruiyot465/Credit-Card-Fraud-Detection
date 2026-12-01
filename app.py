import json
from pathlib import Path
import streamlit as st
import pandas as pd
from src.data import save_data
from src.modeling import train_and_evaluate

st.set_page_config(page_title="Fraud Risk Lab",page_icon="◈",layout="wide")
st.markdown("<style>.stApp{background:#10151d;color:#f2eee2}[data-testid=stSidebar]{background:#171d27}div[data-testid=stMetric]{background:#1b222d;padding:14px;border:1px solid #363c47;border-radius:10px}.stButton>button{background:#d8b75a;color:#15191f;font-weight:700}</style>",unsafe_allow_html=True)
st.title("Fraud Risk Lab")
st.caption("Explore a synthetic transaction dataset and compare rare-event models with a review-threshold control.")
st.warning("Educational synthetic-data demo. A flag is only a review signal; do not use this app to block transactions.",icon="⚠️")
with st.sidebar:
    st.header("Experiment")
    threshold=st.slider("Review threshold",0.05,0.95,0.35,0.05)
    seed=st.number_input("Random seed",0,99999,42)
    run=st.button("Run evaluation",use_container_width=True)
if run or "fraud_report" not in st.session_state:
    with st.spinner("Generating synthetic transactions and comparing models..."):
        frame=save_data(seed=int(seed))
        result=train_and_evaluate(frame,threshold=float(threshold),seed=int(seed))
        st.session_state["fraud_report"]={"metrics":result["metrics"],"selected":result["selected_model"],"threshold":threshold}
        st.session_state["fraud_frame"]=frame
report=st.session_state["fraud_report"]
metrics=report["metrics"]; selected=report["selected"]; best=metrics[selected]
a,b,c,d=st.columns(4)
a.metric("Selected model",selected.replace("_"," ").title())
b.metric("Average precision",f"{best['average_precision']:.3f}")
c.metric("Precision at threshold",f"{best['precision_at_threshold']:.1%}")
d.metric("Review rate",f"{best['review_rate']:.1%}")
left,right=st.columns([1,1])
with left:
    st.subheader("Compare model behavior")
    st.bar_chart(pd.DataFrame({name:{"Average precision":v["average_precision"],"ROC-AUC":v["roc_auc"],"Precision":v["precision_at_threshold"],"Recall":v["recall_at_threshold"]} for name,v in metrics.items()}).T)
with right:
    st.subheader("Review workload")
    st.write(f"At a threshold of **{report['threshold']:.0%}**, the demo flags **{best['review_rate']:.1%}** of holdout transactions for review.")
    st.json(best["confusion_matrix_tn_fp_fn_tp"],expanded=False)
with st.expander("Synthetic transaction sample"):
    st.dataframe(st.session_state["fraud_frame"].head(25),use_container_width=True)
st.caption("Metrics use a stratified holdout split. Threshold changes trade off precision, recall, and review volume.")
