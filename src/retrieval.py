"""Qdrant named vectors + TF-IDF lexical retrieval + SQL structured filtering."""
import sqlite3
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

def rrf(rankings, k=60):
    scores = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking,1):
            scores[item] = scores.get(item,0.0) + 1/(k+rank)
    return sorted(scores, key=lambda item: (-scores[item], item))

class ResearchIndex:
    def __init__(self, df, image, text):
        from qdrant_client import QdrantClient, models
        self.df = df.reset_index(drop=True).copy()
        self.image, self.text = image, text
        self.client = QdrantClient(":memory:")
        self.collection = "radiology"
        self.models = models
        config = {name: models.VectorParams(size=text.shape[1], distance=models.Distance.COSINE)
                  for name in ["image","text"]}
        self.client.create_collection(self.collection, vectors_config=config)
        # Both vectors share the CLIP embedding space; separate named fields preserve provenance.
        for start in range(0,len(self.df),128):
            points = [models.PointStruct(id=i, vector={"image":image[i].tolist(),
                        "text":text[i].tolist()}, payload={"image_id":self.df.iloc[i].image_id})
                      for i in range(start,min(start+128,len(self.df)))]
            self.client.upsert(self.collection, points=points, wait=True)
        self.lex = TfidfVectorizer(stop_words="english", ngram_range=(1,2), sublinear_tf=True)
        self.lex_matrix = self.lex.fit_transform(self.df.caption)
        self.db = sqlite3.connect(":memory:", check_same_thread=False)
        self.df.assign(row_id=np.arange(len(self.df))).to_sql("figures",self.db,index=False)
        self.db.execute("CREATE TABLE concept(row_id INTEGER, cui TEXT)")
        rows = [(i,c.strip()) for i,x in enumerate(self.df.cuis)
                for c in x.split(";") if c.strip()]
        self.db.executemany("INSERT INTO concept VALUES (?,?)", rows)
        self.db.execute("CREATE INDEX idx_cui ON concept(cui)")
        self.db.commit()

    def allowed(self, cui=None):
        if not cui:
            return list(range(len(self.df)))
        return [r[0] for r in self.db.execute(
            "SELECT DISTINCT row_id FROM concept WHERE cui = ?",(cui,))]

    def counts(self, cui=None):
        ids = self.allowed(cui)
        return {"matching_figures":len(ids),
                "distinct_articles":int(self.df.iloc[ids].pmcid.nunique())}

    def dense(self, query_vec, using, allowed=None, limit=10):
        if allowed is not None and not allowed:
            return []
        filt = (self.models.Filter(must=[self.models.HasIdCondition(has_id=allowed)])
                if allowed is not None else None)
        hits = self.client.query_points(collection_name=self.collection, using=using,
                query=query_vec.tolist(), query_filter=filt, limit=limit,
                with_payload=False).points
        return [(int(h.id),float(h.score)) for h in hits]

    def lexical(self, query, allowed, limit=10):
        if not query or not allowed:
            return []
        scores = (self.lex_matrix @ self.lex.transform([query]).T).toarray().ravel()
        return sorted([i for i in allowed if scores[i]>0],
                      key=lambda i: (-scores[i],i))[:limit]

    def retrieve(self, question="", text_vec=None, image_vec=None, cui=None, k=5):
        allowed = self.allowed(cui)
        ranks, raw = [], {}
        for query, modality in [(text_vec,"text_query"),(image_vec,"image_query")]:
            if query is not None:
                for using in ["text","image"]:
                    channel = modality+"_to_"+using
                    hits = self.dense(query,using,allowed,limit=max(k*4,20))
                    raw[channel] = hits
                    ranks.append([i for i,_ in hits])
        lexical = self.lexical(question, allowed, max(k*4,20))
        if lexical:
            ranks.append(lexical)
        items = rrf(ranks)[:k]
        sources=[]
        for rank, i in enumerate(items,1):
            row = self.df.iloc[i].to_dict()
            row.update(evidence_id=f"E{rank}",
                       similarities={channel: next((s for j,s in hits if j==i),None)
                                     for channel,hits in raw.items()})
            sources.append(row)
        return sources
