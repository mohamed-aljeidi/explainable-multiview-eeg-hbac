#!/usr/bin/env python3
"""Tabular XAI: SHAP feature importance per class on the engineered-feature CatBoost model.
Completes the 5th XAI evidence type (important tabular signal features). Saves figure + CSV."""
import os, numpy as np, pandas as pd
from catboost import CatBoostClassifier, Pool
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
GP="/teamspace/studios/this_studio/Graduation Project"; DATA=GP+"/data"
ART=GP+"/artifacts/Tabular_v1"; XAI=GP+"/artifacts/XAI"; os.makedirs(XAI,exist_ok=True)
CL=["seizure","lpd","gpd","lrda","grda","other"]; DISP=["Seizure","LPD","GPD","LRDA","GRDA","Other"]; VOTE=[f"{c}_vote" for c in CL]

# feature names matching tabular_v2 extraction (16 ch x 25 + 120 connectivity + 5 asymmetry = 525)
band=["delta","theta","alpha","beta","gamma"]
perch=[f"{b}_pow" for b in band]+[f"{b}_rel" for b in band]+["spec_entropy","hjorth_act","hjorth_mob",
       "hjorth_comp","line_length","rms","zcr","std","skew","kurt","spec_edge_freq","peak_freq",
       "ratio_theta_alpha","ratio_alpha_beta","ratio_slow_fast"]
CH=["Fp1-F7","F7-T3","T3-T5","T5-O1","Fp1-F3","F3-C3","C3-P3","P3-O1",
    "Fp2-F4","F4-C4","C4-P4","P4-O2","Fp2-F8","F8-T4","T4-T6","T6-O2"]
names=[f"{cn}|{f}" for cn in CH for f in perch]
names+=[f"conn_{CH[i]}~{CH[j]}" for i in range(16) for j in range(i+1,16)]
names+=[f"asym_{b}" for b in band]

df=pd.read_csv(DATA+"/folds.csv"); keys=["eeg_id"]+VOTE
rec=df.drop_duplicates(keys).reset_index(drop=True).copy()
RAW=rec[VOTE].to_numpy(np.float32); vt=RAW.sum(1).astype(int); ylab=(RAW/RAW.sum(1,keepdims=True)).argmax(1)
X=np.nan_to_num(np.load(ART+"/features_v2.npy"),nan=0,posinf=0,neginf=0)
assert X.shape[1]==len(names), (X.shape[1],len(names))
print("X",X.shape,"names",len(names))

m=CatBoostClassifier(loss_function="MultiClass",classes_count=6,iterations=500,depth=7,learning_rate=0.05,
                     random_seed=2024,verbose=0,task_type="GPU",devices="0")
m.fit(X,ylab,sample_weight=vt)
sv=m.get_feature_importance(Pool(X,ylab),type="ShapValues")   # (N, classes, nfeat+1)
imp=np.abs(sv[:,:,:-1]).mean(0)                                 # (classes, nfeat) mean|SHAP|
impdf=pd.DataFrame(imp.T,index=names,columns=DISP)
impdf.to_csv(XAI+"/tabular_shap_importance.csv")

fig,axes=plt.subplots(2,3,figsize=(16,9))
for ci in range(6):
    ax=axes[ci//3,ci%3]; top=impdf[DISP[ci]].sort_values(ascending=False).head(12)[::-1]
    ax.barh(range(len(top)),top.values,color="tab:green"); ax.set_yticks(range(len(top))); ax.set_yticklabels(top.index,fontsize=7)
    ax.set_title(f"{DISP[ci]} — top SHAP features",fontsize=11)
fig.suptitle("Tabular branch SHAP — most important engineered EEG features per class",fontsize=13)
fig.tight_layout(); fig.savefig(XAI+"/tabular_shap_per_class.png",dpi=130); plt.close()
print("TOP feature per class:")
for c in DISP: print(f"  {c:9s}: {impdf[c].idxmax()}")
print("saved tabular_shap_per_class.png + tabular_shap_importance.csv\nDONE")
