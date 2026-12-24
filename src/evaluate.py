"""Paired cross-modal retrieval evaluation, not diagnostic accuracy."""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from .retrieval import rrf

def ranks_for(scores):
    # Exact paired image/caption ID = one relevant item per query.
    order = np.argsort(-scores,axis=1,kind="stable")
    return np.argmax(order == np.arange(len(scores))[:,None], axis=1)+1

def metrics(ranks):
    return {"Recall@1":float(np.mean(ranks<=1)), "Recall@5":float(np.mean(ranks<=5)),
            "Recall@10":float(np.mean(ranks<=10)), "MRR":float(np.mean(1/ranks)),
            "NDCG@10":float(np.mean(np.where(ranks<=10,1/np.log2(ranks+1),0)))}

def grouped_bootstrap(ranks, groups, k=5, b=500, seed=42):
    rng=np.random.default_rng(seed)
    groups=np.asarray(groups)
    unique=np.unique(groups)
    by_group=[np.flatnonzero(groups==g) for g in unique]
    estimates=[]
    for _ in range(b):
        ix=np.concatenate([by_group[j] for j in rng.integers(len(unique),size=len(unique))])
        estimates.append(np.mean(ranks[ix]<=k))
    return np.quantile(estimates,[.025,.975]).tolist()

def evaluate_retrieval(df,image,text):
    """Test-only gallery contains paired answers; no training or tuning on test gallery."""
    ix=np.flatnonzero(df.split.to_numpy()=="test")
    im,tx=image[ix],text[ix]
    groups=df.iloc[ix].pmcid.to_numpy()
    sim=tx@im.T
    rows=[]
    for label,scores in [("text caption → image",sim),("image → caption",sim.T)]:
        ranks=ranks_for(scores)
        lower,upper=grouped_bootstrap(ranks,groups)
        rows.append({"task":label,**metrics(ranks),"R@5 CI lower":lower,"R@5 CI upper":upper})
    # Random ranking expectation with one relevant gallery item per query.
    n=len(ix)
    rows.append({"task":"random ranking (expected)","Recall@1":1/n,"Recall@5":min(5/n,1),
                 "Recall@10":min(10/n,1),"MRR":float(np.mean(1/np.arange(1,n+1))),
                 "NDCG@10":float(np.sum(1/np.log2(np.arange(1,min(10,n)+1)+1))/n)})
    return pd.DataFrame(rows)

def similarity_threshold(df,image):
    """Exploratory low-similarity flag: 5th percentile on validation-to-train images."""
    tr=image[df.split=="train"]; va=image[df.split=="validation"]
    return float(np.quantile((va@tr.T).max(axis=1),.05))

def ablation(df,image,text,k=5):
    """Test query → train gallery; relevance proxy = at least one shared manual CUI.
    This compares retrieval configurations, not diagnostic similarity.
    """
    tr=np.flatnonzero(df.split.to_numpy()=="train")
    te=np.flatnonzero(df.split.to_numpy()=="test")
    gallery=df.iloc[tr].reset_index(drop=True)
    queries=df.iloc[te].reset_index(drop=True)
    imtr,txtr=image[tr],text[tr]
    imte,txte=image[te],text[te]
    lexical=TfidfVectorizer(stop_words="english",ngram_range=(1,2)).fit(gallery.caption)
    ls=(lexical.transform(queries.caption)@lexical.transform(gallery.caption).T).toarray()
    sims={"text→text":txte@txtr.T,"image→image":imte@imtr.T,
          "image→text":imte@txtr.T,"text→image":txte@imtr.T,"lexical":ls}
    orders={key:np.argsort(-v,axis=1,kind="stable") for key,v in sims.items()}
    gallery_cuis=[set(x.split(";")) for x in gallery.cuis]
    query_cuis=[set(x.split(";")) for x in queries.cuis]
    detail=[]
    for i,truth in enumerate(query_cuis):
        relevant=np.array([bool(truth & g) for g in gallery_cuis],dtype=int)
        if not relevant.any(): continue
        candidate=max(k*4,20)
        lexical_order=[int(j) for j in orders["lexical"][i] if ls[i,j]>0][:candidate]
        configs={"text only":orders["text→text"][i,:k],
                 "image only":orders["image→image"][i,:k],
                 "lexical only":orders["lexical"][i,:k],
                 "multimodal RRF":rrf([list(orders[key][i,:candidate]) for key in
                     ["text→text","image→image","image→text","text→image"]]+[lexical_order])[:k]}
        for name,rank in configs.items():
            hits=relevant[np.asarray(rank,dtype=int)]
            dcg=sum(hit/np.log2(j+2) for j,hit in enumerate(hits))
            ideal=sum(1/np.log2(j+2) for j in range(min(k,int(relevant.sum()))))
            detail.append({"query_id":queries.iloc[i].image_id,"pmcid":queries.iloc[i].pmcid,
                           "configuration":name,"precision@5":hits.mean(),
                           "recall@5":hits.sum()/relevant.sum(),"ndcg@5":dcg/ideal})
    detail=pd.DataFrame(detail)
    if detail.empty: raise ValueError("No shared manual concepts between test and gallery.")
    summary=detail.groupby("configuration")[["precision@5","recall@5","ndcg@5"]].mean()
    # Paired article-cluster bootstrap of multimodal minus text-only nDCG.
    pair=detail.pivot(index=["query_id","pmcid"],columns="configuration",values="ndcg@5").reset_index()
    delta=(pair["multimodal RRF"]-pair["text only"]).to_numpy()
    groups=pair.pmcid.to_numpy(); unique=np.unique(groups)
    ix=[np.flatnonzero(groups==g) for g in unique]
    rng=np.random.default_rng(42)
    boot=[delta[np.concatenate([ix[j] for j in rng.integers(len(ix),size=len(ix))])].mean()
          for _ in range(500)]
    comparison={"mean_paired_ndcg_difference":float(delta.mean()),
                "cluster_bootstrap_95_ci":np.quantile(boot,[.025,.975]).tolist(),
                "evaluated_queries":len(pair),"relevance":"shared manual CUI (proxy)"}
    return summary.reset_index(),detail,comparison
