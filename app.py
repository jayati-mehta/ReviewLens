import pandas as pd
import plotly.express as px
import streamlit as st
from model import analyze, keywords, load_data, train

st.set_page_config(page_title="ReviewLens",layout="wide")
st.title("ReviewLens | Voice of the customer")
st.caption("Demo model trained on fictional reviews. Confidence is not calibrated.")
data=load_data()
uploaded=st.file_uploader("Optional CSV with a text column",type="csv")
if uploaded:
    try:
        data=pd.read_csv(uploaded)
        if "text" not in data or len(data)>10000:
            raise ValueError("Provide a text column and at most 10,000 rows")
        data=data.dropna(subset=["text"])
        data=data[data.text.astype(str).str.strip().ne("")]
    except Exception as exc:
        st.error(str(exc))
        st.stop()
if data.empty:
    st.warning("No reviews to analyze")
    st.stop()
results=pd.DataFrame([analyze(str(t)) for t in data.text])
data=data.assign(prediction=results.sentiment.to_numpy(),confidence=results.confidence.to_numpy())
counts=data.prediction.value_counts().rename_axis("sentiment").reset_index(name="count")
a,b=st.columns(2)
a.metric("Reviews",len(data))
b.metric("Negative share",f"{(data.prediction=='negative').mean():.1%}")
st.plotly_chart(px.bar(counts,x="sentiment",y="count"),use_container_width=True)
terms=pd.DataFrame(keywords(data.loc[data.prediction=="negative","text"].astype(str).tolist()))
if not terms.empty:
    st.plotly_chart(px.bar(terms,x="score",y="term",orientation="h",title="Common negative review terms"),use_container_width=True)
st.dataframe(data)
st.download_button("Export results",data.to_csv(index=False),"analysis.csv")
st.subheader("Try a review")
review=st.text_area("Review text")
if review.strip():
    st.json(analyze(review))
_,report,matrix,labels=train()
st.subheader("Synthetic holdout evaluation")
st.dataframe(pd.DataFrame({k:v for k,v in report.items() if isinstance(v,dict)}).T)
st.plotly_chart(px.imshow(matrix,x=labels,y=labels,text_auto=True,labels={"x":"Predicted","y":"Actual"},title="Confusion matrix"),use_container_width=True)
