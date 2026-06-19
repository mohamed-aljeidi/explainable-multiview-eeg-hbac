#!/usr/bin/env python3
"""XAI VALIDATION via occlusion: does masking the top-Grad-CAM channels hurt more than masking random
channels? If yes, the explanations are evidence-backed (not decorative). EEG anchor model."""
import os, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F, timm
GP="/teamspace/studios/this_studio/Graduation Project"; DATA=GP+"/data"; EEG_CACHE=DATA+"/eeg_cache_18ch_200hz"
CKPT=GP+"/Checkpoints/VIPEEGNet_Stage2Fix_v1/fold0_best_stage2.pt"; XAI=GP+"/artifacts/XAI"
CL=["seizure","lpd","gpd","lrda","grda","other"]; VOTE=[f"{c}_vote" for c in CL]
SFREQ=200; WIN=10000; CLIP=1024; KEEP=list(range(0,8))+list(range(10,18)); BACKBONE="tf_efficientnetv2_b3.in1k"
DEV="cuda" if torch.cuda.is_available() else "cpu"; K=3; NPER=12; NEUTRAL=127.5

class EEGToImage(nn.Module):
    def __init__(s,n_ch=16,k=10,npc=10,nc=3):
        super().__init__(); s.k,s.n_color,s.n_per=k,nc,npc; s.conv=nn.Conv1d(1,npc*nc,k,stride=k,bias=False)
    def _w(s): w=s.conv.weight.abs(); return w/(w.sum(2,keepdim=True)+1e-8)
    def forward(s,x):
        B,C,T=x.shape; y=F.conv1d(x.reshape(B*C,1,T),s._w(),stride=s.k); Tn=y.shape[-1]
        return y.reshape(B,C,s.n_color,s.n_per,Tn).permute(0,2,1,3,4).reshape(B,s.n_color,C*s.n_per,Tn)
class VIPEEGNet(nn.Module):
    def __init__(s):
        super().__init__(); s.to_image=EEGToImage(); s.backbone=timm.create_model(BACKBONE,pretrained=False,num_classes=0,global_pool="")
        s.drop=nn.Dropout(0.5); s.head=nn.Linear(s.backbone.num_features,6)
    def forward(s,x):
        img=s.to_image(x)/127.5-1.0; fm=s.backbone.forward_features(img); w=fm.shape[-1]
        return s.head(s.drop(fm[...,(w-1)//2:w//2+1].mean((2,3))))
model=VIPEEGNet(); model.load_state_dict(torch.load(CKPT,map_location="cpu")); model.eval().to(DEV)
acts={}; grads={}
model.backbone.conv_head.register_forward_hook(lambda m,i,o: acts.__setitem__("a",o))
model.backbone.conv_head.register_full_backward_hook(lambda m,gi,go: grads.__setitem__("g",go[0]))

df=pd.read_csv(DATA+"/folds.csv"); keys=["eeg_id"]+VOTE
rec=df.drop_duplicates(keys).reset_index(drop=True).copy()
RAW=rec[VOTE].to_numpy(np.float32); rec["vt"]=RAW.sum(1).astype(int); rec[CL]=RAW/np.clip(RAW.sum(1,keepdims=True),1e-7,None)
offm=df.groupby(keys)["eeg_label_offset_seconds"].apply(lambda s: sorted(set(int(round(x)) for x in s))).to_dict()
def window(r):
    o=offm[tuple(r[k] for k in keys)]; off=o[len(o)//2]; arr=np.load(f"{EEG_CACHE}/{int(r.eeg_id)}.npy")
    T=arr.shape[1]; st=max(0,min(int(off*SFREQ),max(0,T-WIN))); w=np.asarray(arr[:,st:st+WIN],np.float32)
    if w.shape[1]<WIN: w=np.pad(w,((0,0),(0,WIN-w.shape[1])),mode="edge")
    w=w[KEEP]; x=np.clip(w,-CLIP,CLIP).copy(); w2=x.copy(); x[4:8]=w2[12:16];x[8:12]=w2[4:8];x[12:16]=w2[8:12]
    return ((x+CLIP)/(2*CLIP)*255.0).astype(np.float32)
def predprob(x,cls):
    with torch.no_grad(): return float(model(torch.tensor(x[None]).to(DEV)).softmax(1)[0,cls])
def cam_of(x,cls):
    xt=torch.tensor(x[None]).to(DEV); model.zero_grad(); out=model(xt); out[0,cls].backward()
    A=acts["a"][0]; G=grads["g"][0]; cam=F.relu((G.mean((1,2),keepdim=True)*A).sum(0))
    return F.interpolate(cam[None,None],size=(160,1000),mode="bilinear")[0,0].detach().cpu().numpy()
TW=1500   # occluded time-window width in input samples (7.5 s)
rng=np.random.default_rng(0); dtopC=[]; drandC=[]; dtopT=[]; drandT=[]
for ci in range(6):
    cand=rec[(rec.vt>=10)&(rec[CL].to_numpy().argmax(1)==ci)]; got=0
    for _,r in cand.head(80).iterrows():
        x=window(r); p0=predprob(x,ci)
        if np.argmax([predprob(x,c) for c in range(6)])!=ci or p0<0.3: continue
        cam=cam_of(x,ci)
        # ---- channel occlusion (top vs random K channels) ----
        impc=cam.reshape(16,10,1000).mean((1,2)); top=np.argsort(impc)[-K:]
        xt=x.copy(); xt[top]=NEUTRAL; dtopC.append(p0-predprob(xt,ci))
        ran=rng.choice(16,K,replace=False); xr=x.copy(); xr[ran]=NEUTRAL; drandC.append(p0-predprob(xr,ci))
        # ---- time-window occlusion (top vs random window) ----
        impt=cam.mean(0)                                          # (1000,) over image-time
        prof=np.interp(np.arange(WIN), np.linspace(0,WIN,1000), impt)
        csum=np.convolve(prof,np.ones(TW),"valid"); s_top=int(csum.argmax())
        xt2=x.copy(); xt2[:,s_top:s_top+TW]=NEUTRAL; dtopT.append(p0-predprob(xt2,ci))
        s_rnd=int(rng.integers(0,WIN-TW)); xr2=x.copy(); xr2[:,s_rnd:s_rnd+TW]=NEUTRAL; drandT.append(p0-predprob(xr2,ci))
        got+=1
        if got>=NPER: break
from scipy.stats import wilcoxon
import json
def summarize(tag,dt,dr,unit):
    dt=np.array(dt); dr=np.array(dr); p=wilcoxon(dt,dr,alternative="greater").pvalue
    val=bool(p<0.05 and dt.mean()>dr.mean())
    print(f"[{tag}] n={len(dt)} drop TOP={dt.mean():.4f} RANDOM={dr.mean():.4f} ratio={dt.mean()/max(dr.mean(),1e-6):.2f}x p={p:.2e} -> {'VALIDATED' if val else 'weak'}")
    return {"unit":unit,"n":int(len(dt)),"mean_drop_top":round(float(dt.mean()),4),"mean_drop_random":round(float(dr.mean()),4),
            "ratio":round(float(dt.mean()/max(dr.mean(),1e-6)),2),"wilcoxon_p":float(p),"validated":val}
out={"channel":summarize(f"CHANNEL top-{K}",dtopC,drandC,"channels"),
     "time":summarize(f"TIME {TW/SFREQ:.1f}s window",dtopT,drandT,"time")}
json.dump(out,open(XAI+"/occlusion_validation.json","w"),indent=2); print("saved occlusion_validation.json")
