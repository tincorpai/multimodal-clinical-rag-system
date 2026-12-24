"""One-command reproducible data + embedding + modeling pipeline."""
import argparse
import json
from pathlib import Path
from .data import prepare_data
from .embeddings import Embedder, embed_manifest
from .evaluate import evaluate_retrieval, similarity_threshold, ablation
from .modeling import fit_modality

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--n",type=int,default=600)
    args=parser.parse_args()
    df=prepare_data(args.n)
    image,text=embed_manifest(df,Embedder())
    reports=Path("reports"); reports.mkdir(exist_ok=True)
    metrics=evaluate_retrieval(df,image,text)
    metrics.to_csv(reports/"retrieval_metrics.csv",index=False)
    abl,detail,delta=ablation(df,image,text)
    abl.to_csv(reports/"ablation_metrics.csv",index=False)
    detail.to_csv(reports/"ablation_per_query.csv",index=False)
    (reports/"ablation_comparison.json").write_text(json.dumps(delta,indent=2))
    mod,cm=fit_modality(df,image)
    mod.to_csv(reports/"modality_metrics.csv",index=False)
    (Path("artifacts")/"threshold.json").write_text(json.dumps(
        {"image_similarity_q05":similarity_threshold(df,image)},indent=2))
    print(metrics.to_string(index=False))
    print(mod.to_string(index=False)); print("Confusion matrix:",cm)

if __name__=="__main__":
    main()
