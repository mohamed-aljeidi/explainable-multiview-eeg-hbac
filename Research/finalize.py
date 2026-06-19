#!/usr/bin/env python3
"""Finalization pass on the saved OOF predictions (CPU, no training). Produces a thesis-fair results
package: 3 eval settings per branch+fusion, NESTED scalar & classwise fusion (+ branch contribution),
NESTED temperature calibration, uncertainty vs vote-entropy, reliability diagram. Leakage-free."""
import os, json, numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.stats import spearmanr, entropy as sp_entropy
from sklearn.metrics import f1_score, balanced_accuracy_score, roc_auc_score
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
GP="/teamspace/studios/this_studio/Graduation Project"; OUT=GP+"/artifacts/Finalization"; os.makedirs(OUT,exist_ok=True)
CL=["seizure","lpd","gpd","lrda","grda","other"]; DISP=["Seizure","LPD","GPD","LRDA","GRDA","Other"]
PR=[f"pred_{c}" for c in CL]; TR=[f"true_{c}" for c in CL]; HV=10

def kkl(yt,yp,e=1e-7):
    yt=np.clip(yt,0,None);yt=yt/yt.sum(1,keepdims=True);yp=np.clip(yp,e,1);yp=yp/yp.sum(1,keepdims=True)
    return float(np.mean(np.sum(yt*(np.log(np.clip(yt,e,1))-np.log(yp)),1)))
def wkl(yt,yp,w,e=1e-7):
    yt=yt/yt.sum(1,keepdims=True);yp=np.clip(yp,e,1);yp=yp/yp.sum(1,keepdims=True)
    per=np.sum(yt*(np.log(np.clip(yt,e,1))-np.log(yp)),1); return float((per*w).sum()/w.sum())
def ece(Y,P,nb=10):
    tl=Y.argmax(1);pl=P.argmax(1);c=P.max(1);cor=(pl==tl).astype(float);ed=np.linspace(0,1,nb+1);e=0
    for i in range(nb):
        m=(c>ed[i])&(c<=ed[i+1])
        if m.sum(): e+=m.mean()*abs(cor[m].mean()-c[m].mean())
    return float(e)
def brier(Y,P): return float(np.mean(np.sum((P-Y)**2,1)))

a=pd.read_parquet(GP+"/artifacts/VIPEEGNet_Stage2Fix_v1/oof_predictions.parquet")
b=pd.read_parquet(GP+"/artifacts/Spectrogram_v1/oof_predictions.parquet")
t=pd.read_parquet(GP+"/artifacts/Tabular_v1/oof_predictions.parquet")
m=a.merge(b[["sign_id"]+PR],on="sign_id",suffixes=("","_b")).merge(t[["sign_id"]+PR],on="sign_id",suffixes=("","_t"))
Y=m[TR].to_numpy(); fold=m["fold"].to_numpy(); nrows=m["n_rows"].to_numpy(); vt=m["rec_vote_total"].to_numpy(); hv=vt>=HV
Pe=m[PR].to_numpy(); Ps=m[[f"{p}_b" for p in PR]].to_numpy(); Pt=m[[f"{p}_t" for p in PR]].to_numpy()
print("merged",len(m),"records | high-vote",int(hv.sum()))

# ---- 1. THREE EVAL SETTINGS per model -------------------------------------------------
def row(name,P):
    yt=Y[hv].argmax(1);yp=P[hv].argmax(1)
    return {"model":name,"KL_expanded":round(wkl(Y,P,nrows),4),"KL_collapsed":round(kkl(Y,P),4),
            "KL_highvote":round(kkl(Y[hv],P[hv]),4),"macroF1_hv":round(f1_score(yt,yp,average="macro",zero_division=0),4),
            "balacc_hv":round(balanced_accuracy_score(yt,yp),4),
            "AUC_hv":round(roc_auc_score(np.eye(6)[yt],P[hv],average="macro",multi_class="ovr"),4),
            "ECE_hv":round(ece(Y[hv],P[hv]),4),"Brier_hv":round(brier(Y[hv],P[hv]),4)}
tbl=[row("EEG",Pe),row("Spectrogram",Ps),row("Tabular",Pt)]

# ---- 2. NESTED fusion (scalar 3-way) + branch contribution ----------------------------
def opt_w(Ps_list,Yt):
    def obj(w):
        P=sum(w[i]*Ps_list[i] for i in range(len(Ps_list)));P=P/P.sum(1,keepdims=True);return kkl(Yt,P)
    r=minimize(obj,np.ones(len(Ps_list))/len(Ps_list),bounds=[(0,1)]*len(Ps_list),
               constraints={"type":"eq","fun":lambda w:w.sum()-1},method="SLSQP")
    return r.x
Psc=np.zeros_like(Y); wsc=[]
for k in sorted(set(fold)):
    tr=(fold!=k)&hv; w=opt_w([Pe[tr],Ps[tr],Pt[tr]],Y[tr]); wsc.append(w)
    P=w[0]*Pe[fold==k]+w[1]*Ps[fold==k]+w[2]*Pt[fold==k]; Psc[fold==k]=P/P.sum(1,keepdims=True)
wsc=np.mean(wsc,0); tbl.append(row("Fusion-scalar (nested)",Psc))
print("scalar fusion branch weights EEG/STFT/TAB:",np.round(wsc,3))

# ---- 3. NESTED classwise fusion (6x3 matrix) + per-class branch contribution ----------
def opt_cw(Pl,Yt):
    nb=len(Pl)
    def build(W):
        W=W.reshape(6,nb); P=sum(W[:,i][None,:]*Pl[i] for i in range(nb)); return P/P.sum(1,keepdims=True)
    def obj(W): return kkl(Yt,build(W))
    cons=[{"type":"eq","fun":(lambda W,c=c: W.reshape(6,nb)[c].sum()-1)} for c in range(6)]
    r=minimize(obj,np.ones(6*nb)/nb,bounds=[(0,1)]*(6*nb),constraints=cons,method="SLSQP",options={"maxiter":200})
    return r.x.reshape(6,nb)
Pcw=np.zeros_like(Y); Wcw=[]
for k in sorted(set(fold)):
    tr=(fold!=k)&hv; W=opt_cw([Pe[tr],Ps[tr],Pt[tr]],Y[tr]); Wcw.append(W)
    P=sum(W[:,i][None,:]*[Pe,Ps,Pt][i][fold==k] for i in range(3)); Pcw[fold==k]=P/P.sum(1,keepdims=True)
Wcw=np.mean(Wcw,0); tbl.append(row("Fusion-classwise (nested)",Pcw))
pd.DataFrame(Wcw,index=DISP,columns=["EEG","Spectrogram","Tabular"]).round(3).to_csv(OUT+"/classwise_branch_contribution.csv")

# ---- pick best fusion, ---- 4. NESTED temperature calibration -------------------------
best="classwise" if kkl(Y[hv],Pcw[hv])<kkl(Y[hv],Psc[hv]) else "scalar"
Pbest=Pcw if best=="classwise" else Psc
def sharp(P,T,e=1e-7): q=np.clip(P,e,1)**(1/T); return q/q.sum(1,keepdims=True)
Pcal=np.zeros_like(Y); Ts=np.round(np.arange(0.5,2.01,0.05),3)
for k in sorted(set(fold)):
    tr=(fold!=k)&hv; Tk=min(Ts,key=lambda T:kkl(Y[tr],sharp(Pbest[tr],T))); Pcal[fold==k]=sharp(Pbest[fold==k],Tk)
tbl.append(row(f"Fusion-{best}+calib (nested)",Pcal))

# ---- 5. uncertainty vs vote-entropy + reliability diagram -----------------------------
pred_ent=sp_entropy(np.clip(Pbest[hv],1e-7,1),axis=1); vote_ent=sp_entropy(np.clip(Y[hv],1e-7,1),axis=1)
rho=spearmanr(pred_ent,vote_ent).correlation
res=pd.DataFrame(tbl); res.to_csv(OUT+"/finalization_metrics.csv",index=False)
print(res.to_string(index=False)); print(f"\nbest fusion = {best} | uncertainty<->vote-entropy Spearman rho = {rho:.3f}")

fig,ax=plt.subplots(1,2,figsize=(11,4.5))
c=Pcal[hv].max(1);cor=(Pcal[hv].argmax(1)==Y[hv].argmax(1)).astype(float);ed=np.linspace(0,1,11);xs=[];ac=[];cf=[]
for i in range(10):
    mk=(c>ed[i])&(c<=ed[i+1])
    if mk.sum(): xs.append((ed[i]+ed[i+1])/2);ac.append(cor[mk].mean());cf.append(c[mk].mean())
ax[0].plot([0,1],[0,1],"k--");ax[0].plot(cf,ac,"o-",color="tab:red");ax[0].set_title(f"Reliability (calibrated, ECE={ece(Y[hv],Pcal[hv]):.3f})");ax[0].set_xlabel("confidence");ax[0].set_ylabel("accuracy")
ax[1].scatter(vote_ent,pred_ent,s=4,alpha=0.2);ax[1].set_title(f"Predicted vs expert-vote entropy (rho={rho:.2f})");ax[1].set_xlabel("expert vote entropy");ax[1].set_ylabel("predicted entropy")
fig.tight_layout();fig.savefig(OUT+"/reliability_and_uncertainty.png",dpi=130);plt.close()
json.dump({"best_fusion":best,"scalar_weights":dict(zip(["EEG","Spectrogram","Tabular"],np.round(wsc,3).tolist())),
           "uncertainty_voteentropy_spearman":round(float(rho),3)},open(OUT+"/finalization_summary.json","w"),indent=2)
print("SAVED to",OUT)
