"""Image-only statistical modality classification: not a patient risk model."""
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (roc_auc_score, average_precision_score, brier_score_loss,
                             accuracy_score, confusion_matrix, log_loss)

def fit_modality(df, image, output="artifacts"):
    train=df.split.to_numpy()=="train"
    val=df.split.to_numpy()=="validation"
    test=df.split.to_numpy()=="test"
    y=df.target_ct.to_numpy(dtype=int)
    base=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=2000))
    base.fit(image[train],y[train])
    # Calibrate with disjoint article groups; use validation decisions only.
    calibrator=LogisticRegression(C=1.0,max_iter=1000)
    calibrator.fit(base.decision_function(image[val]).reshape(-1,1),y[val])
    prob=calibrator.predict_proba(base.decision_function(image[test]).reshape(-1,1))[:,1]
    raw=base.predict_proba(image[test])[:,1]
    rows=[]
    for label,p in [("uncalibrated",raw),("validation-calibrated",prob)]:
        rows.append({"model":label,"AUROC":roc_auc_score(y[test],p),
                     "AUPRC":average_precision_score(y[test],p),
                     "Brier":brier_score_loss(y[test],p),"Log loss":log_loss(y[test],p),
                     "accuracy@0.5":accuracy_score(y[test],p>=.5),
                     "test_prevalence":float(np.mean(y[test]))})
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    joblib.dump({"base":base,"calibrator":calibrator},output/"modality.joblib")
    pd.DataFrame({"image_id":df.loc[test,"image_id"],"pmcid":df.loc[test,"pmcid"],
                  "y":y[test],"raw_probability":raw,"calibrated_probability":prob}).to_csv(
                      output/"test_predictions.csv",index=False)
    return pd.DataFrame(rows),confusion_matrix(y[test],prob>=.5)

def predict_modality(bundle, vectors):
    score=bundle["base"].decision_function(vectors).reshape(-1,1)
    return bundle["calibrator"].predict_proba(score)[:,1]

def linear_explanation(bundle, vector, background):
    """Exact additive contributions on the calibrated log-odds scale using a
    training-mean baseline (linear SHAP under interventional background semantics)."""
    scaler,lr=bundle["base"].steps[0][1],bundle["base"].steps[1][1]
    cal=bundle["calibrator"]
    z=scaler.transform(np.asarray(vector).reshape(1,-1))[0]
    mean=scaler.transform(background).mean(axis=0)
    effective=lr.coef_[0]*cal.coef_[0,0]
    baseline=float(cal.intercept_[0]+cal.coef_[0,0]*(lr.intercept_[0]+lr.coef_[0]@mean))
    contributions=(z-mean)*effective
    return baseline,contributions
