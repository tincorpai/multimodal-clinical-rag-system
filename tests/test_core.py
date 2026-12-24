"""Offline tests; no model downloads or external API."""
import unittest
import numpy as np
import pandas as pd
from src.data import split_groups
from src.retrieval import rrf
from src.evaluate import ranks_for,metrics,ablation
from src.modeling import fit_modality,linear_explanation,predict_modality
from tempfile import TemporaryDirectory

def fixture():
    return pd.DataFrame({"pmcid":[f"PMC{i//2}" for i in range(80)],
                         "target_ct":[i%2 for i in range(80)],
                         "image_id":[f"fig{i}" for i in range(80)]})

class CoreTests(unittest.TestCase):
    def test_split_no_group_leakage(self):
        df=split_groups(fixture())
        self.assertEqual(len(df),80)
        self.assertTrue((df.groupby("pmcid").split.nunique()==1).all())
        self.assertEqual(set(df.split),{"train","validation","test"})
    def test_rrf(self):
        self.assertEqual(rrf([[2,1],[1,3]])[0],1)
        self.assertEqual(rrf([]),[])
    def test_perfect_retrieval(self):
        ranks=ranks_for(np.eye(6))
        self.assertEqual(metrics(ranks)["Recall@1"],1)
    def test_ablation(self):
        df=split_groups(fixture())
        df["caption"]=["head CT" if x else "wrist image" for x in df.target_ct]
        df["cuis"]=["C0040405" if x else "C1234567" for x in df.target_ct]
        v=np.eye(2,dtype=float)[df.target_ct]
        summary,detail,delta=ablation(df,v,v)
        self.assertEqual(len(summary),4)
        self.assertTrue(summary["ndcg@5"].between(0,1).all())
        self.assertGreater(delta["evaluated_queries"],0)

    def test_calibration_contributions(self):
        import joblib
        from pathlib import Path
        d=split_groups(fixture())
        rng=np.random.default_rng(42)
        x=rng.normal(size=(len(d),5)); x[:,0]+=d.target_ct*2
        with TemporaryDirectory() as temp:
            result,cm=fit_modality(d,x,temp)
            self.assertEqual(cm.sum(),sum(d.split=="test"))
            b=joblib.load(Path(temp)/"modality.joblib")
            baseline,phi=linear_explanation(b,x[0],x[d.split=="train"])
            p=predict_modality(b,x[:1])[0]
            self.assertAlmostEqual(baseline+phi.sum(),np.log(p/(1-p)),places=6)

class IndexAndGraphTests(unittest.TestCase):
    def test_qdrant_filter_and_graph(self):
        try:
            import qdrant_client
            import langgraph
        except ImportError:
            self.skipTest("Install qdrant-client and langgraph to run integration test.")
        from src.retrieval import ResearchIndex
        from src.workflow import build_graph,citations_valid
        d=pd.DataFrame({"image_id":["a","b"],"caption":["chest CT","wrist xray"],
                        "cuis":["C0040405","C1234567"],"concept_names":["CT","Xray"],
                        "pmcid":["PMC1","PMC2"],"article_url":["https://example.org/a","https://example.org/b"]})
        x=np.eye(2,dtype=np.float32); index=ResearchIndex(d,x,x)
        self.assertEqual(index.counts("C0040405")["matching_figures"],1)
        src=index.retrieve(image_vec=x[0],cui="C0040405")
        self.assertEqual([s["image_id"] for s in src],["a"])
        graph=build_graph(index,None)
        result=graph.invoke({"question":"","image_vec":x[0],"cui":"C0040405","use_llm":False})
        self.assertTrue(citations_valid(result["response"],result["sources"]))
        self.assertFalse(citations_valid("[E999]",result["sources"]))

if __name__=="__main__":
    unittest.main()
