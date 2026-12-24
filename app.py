"""Streamlit research demonstration. Run prepare first. Do not upload PHI."""
import os
import json
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import joblib
from src.embeddings import Embedder,load_embeddings
from src.retrieval import ResearchIndex
from src.workflow import build_graph
from src.modeling import predict_modality

st.set_page_config(page_title="Radiology Evidence Explorer",layout="wide")
st.title("Radiology Evidence Explorer")
st.caption("Multimodal RAG • ROCOv2 • Evidence retrieval for research")
st.warning("Research demonstration only. Not a diagnostic or clinical decision tool. "
           "Do not enter patient information, upload clinical records, or use results for patient care.")

@st.cache_resource
def load():
    df=pd.read_csv("data/manifest.csv",keep_default_na=False)
    image,text=load_embeddings(df)
    mask=df.split.to_numpy()=="train"
    index=ResearchIndex(df.loc[mask],image[mask],text[mask])
    model=joblib.load("artifacts/modality.joblib")
    threshold=json.loads(Path("artifacts/threshold.json").read_text())["image_similarity_q05"]
    return df,image,index,model,threshold

@st.cache_resource
def encoder():
    return Embedder(device="cpu")

def get_setting(name):
    value=os.getenv(name)
    if value: return value
    try: return st.secrets.get(name)
    except Exception: return None

if not all(Path(p).exists() for p in ["data/manifest.csv","artifacts/embeddings.npz",
                "artifacts/modality.joblib","artifacts/threshold.json"]):
    st.error("The build artifacts are missing. Run python -m src.prepare --n 600 locally first, "
             "or mount the prepared data and artifacts directories into the Docker container.")
    st.stop()

df, image, index, model, threshold=load()
hold=df[df.split=="test"]
m1,m2,m3=st.columns(3)
m1.metric("Indexed figures",len(index.df))
m2.metric("Indexed articles",index.df.pmcid.nunique())
m3.metric("Held-out examples",len(hold))

with st.sidebar:
    st.header("Retrieval settings")
    mode=st.radio("Query type",["Text only","Image only","Text + image"])
    cuilist=sorted({x.strip() for s in index.df.cuis for x in s.split(";") if x.strip()})
    selected_cui=st.selectbox("Optional UMLS concept filter",["All"]+cuilist)
    use_llm=st.checkbox("Generate an LLM summary (optional)",value=False)
    if use_llm: st.caption("Sends the research question and retrieved public captions to the configured API.")

question=""
if mode != "Image only":
    question=st.text_input("Research question",value="Find chest computed tomography figures",
                           max_chars=500)
selected=None
vector=None
if mode != "Text only":
    chosen=st.selectbox("Choose a held-out published figure",hold.image_id.tolist())
    selected=df[df.image_id==chosen].iloc[0]
    pos=int(df.index[df.image_id==chosen][0])
    vector=image[pos]
    left,right=st.columns([1,2])
    with left:
        st.image(str(Path("data")/selected.image_path),caption=chosen,width=280)
        st.caption(selected.attribution)
        st.markdown(f"[Original article]({selected.article_url})")
    with right:
        p=float(predict_modality(model,vector.reshape(1,-1))[0])
        st.metric("Estimated CT modality label probability",f"{p:.1%}")
        st.caption("Image-only classification of a dataset annotation, not a disease risk score.")
        score=float(np.max(index.image@vector))
        st.write(f"Nearest indexed-image cosine similarity: {score:.3f}")
        if score<threshold:
            st.warning("Low-similarity screening flag: this figure is unlike the validation-derived similarity range. Review retrieval manually.")

if st.button("Retrieve literature evidence",type="primary"):
    if not question.strip() and vector is None:
        st.info("Enter a research query or select an image.")
        st.stop()
    with st.spinner("Retrieving and checking evidence..."):
        # Image-only demo needs no live neural encoder: query vector was precomputed.
        enc=encoder() if question.strip() else None
        graph=build_graph(index,enc,api_key=get_setting("OPENAI_API_KEY"),
                          llm_model=get_setting("OPENAI_MODEL"))
        result=graph.invoke({"question":question,"image_vec":vector,
            "cui":None if selected_cui=="All" else selected_cui,"use_llm":use_llm})
    st.subheader("Research response")
    st.caption(result["mode"])
    st.write(result["response"])
    st.subheader("Supporting figures and captions")
    if not result["sources"]:
        st.info("No matches; modify the search.")
    for src in result["sources"]:
        with st.container(border=True):
            a,b=st.columns([1,2])
            with a:
                st.image(str(Path("data")/src["image_path"]),width=230)
            with b:
                st.markdown(f"**[{src['evidence_id']}] {src['image_id']}**")
                st.write(src["caption"])
                st.caption("UMLS: "+src["cuis"]+" • "+src["concept_names"])
                st.caption(src["attribution"])
                st.markdown(f"[Source article]({src['article_url']})")
                st.write({k:round(v,3) for k,v in src["similarities"].items() if v is not None})

with st.expander("Evaluation methodology"):
    st.write("Article-grouped training, validation and test partitions. The search index contains "
             "only training figures. Paired caption/image retrieval is evaluated in a separate test "
             "gallery. Citation-ID validation checks identifier membership, not factual entailment.")
    for fname in ["retrieval_metrics.csv","ablation_metrics.csv","modality_metrics.csv"]:
        path=Path("reports")/fname
        if path.exists(): st.dataframe(pd.read_csv(path),hide_index=True)
