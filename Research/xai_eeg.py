#!/usr/bin/env python3
"""XAI for the EEG anchor model (VIPEEGNet): Grad-CAM per class + input saliency + learned front-end
kernels. Saves figures to artifacts/XAI/. Interpretability deliverable (no training)."""
import os, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F, timm
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
GP="/teamspace/studios/this_studio/Graduation Project"; DATA=GP+"/data"; EEG_CACHE=DATA+"/eeg_cache_18ch_200hz"
CKPT=GP+"/Checkpoints/VIPEEGNet_Stage2Fix_v1/fold0_best_stage2.pt"
XAI=GP+"/artifacts/XAI"; os.makedirs(XAI,exist_ok=True)
CLASS=["seizure","lpd","gpd","lrda","grda","other"]; VOTE=[f"{c}_vote" for c in CLASS]
DISP=["Seizure","LPD","GPD","LRDA","GRDA","Other"]
SFREQ=200; WIN=10000; CLIP=1024; KEEP=list(range(0,8))+list(range(10,18)); BACKBONE="tf_efficientnetv2_b3.in1k"
DEV="cuda" if torch.cuda.is_available() else "cpu"

class EEGToImage(nn.Module):
    def __init__(s,n_ch=16,k=10,npc=10,nc=3):
        super().__init__(); s.n_ch,s.k,s.n_color,s.n_per=n_ch,k,nc,npc
        s.conv=nn.Conv1d(1,npc*nc,k,stride=k,bias=False)
    def _w(s): w=s.conv.weight.abs(); return w/(w.sum(2,keepdim=True)+1e-8)
    def forward(s,x):
        B,C,T=x.shape; y=F.conv1d(x.reshape(B*C,1,T),s._w(),stride=s.k); Tn=y.shape[-1]
        y=y.reshape(B,C,s.n_color,s.n_per,Tn).permute(0,2,1,3,4).reshape(B,s.n_color,C*s.n_per,Tn); return y
class VIPEEGNet(nn.Module):
    def __init__(s):
        super().__init__(); s.to_image=EEGToImage()
        s.backbone=timm.create_model(BACKBONE,pretrained=False,num_classes=0,global_pool="")
        s.drop=nn.Dropout(0.5); s.head=nn.Linear(s.backbone.num_features,6)
    def forward(s,x):
        img=s.to_image(x)/127.5-1.0; fm=s.backbone.forward_features(img); w=fm.shape[-1]
        c=fm[...,(w-1)//2:w//2+1].mean((2,3)); return s.head(s.drop(c))

model=VIPEEGNet(); sd=torch.load(CKPT,map_location="cpu"); model.load_state_dict(sd); model.eval().to(DEV)
print("loaded",CKPT)

# records + median-offset window
df=pd.read_csv(DATA+"/folds.csv"); keys=["eeg_id"]+VOTE
rec=df.drop_duplicates(keys).reset_index(drop=True).copy()
RAW=rec[VOTE].to_numpy(np.float32); rec["vt"]=RAW.sum(1).astype(int); rec[CLASS]=RAW/np.clip(RAW.sum(1,keepdims=True),1e-7,None)
offm=df.groupby(keys)["eeg_label_offset_seconds"].apply(lambda s: sorted(set(int(round(x)) for x in s))).to_dict()
def window(r):
    o=offm[tuple(r[k] for k in keys)]; off=o[len(o)//2]
    arr=np.load(f"{EEG_CACHE}/{int(r.eeg_id)}.npy"); T=arr.shape[1]; st=max(0,min(int(off*SFREQ),max(0,T-WIN)))
    w=np.asarray(arr[:,st:st+WIN],np.float32)
    if w.shape[1]<WIN: w=np.pad(w,((0,0),(0,WIN-w.shape[1])),mode="edge")
    w=w[KEEP]; w=np.clip(w,-CLIP,CLIP);
    # hemi-swap (valid-mode canonical), then 0..255
    x=w.copy(); w[4:8]=x[12:16]; w[8:12]=x[4:8]; w[12:16]=x[8:12]
    return ((w+CLIP)/(2*CLIP)*255.0).astype(np.float32)

# Grad-CAM hooks on backbone.conv_head
acts={}; grads={}
h1=model.backbone.conv_head.register_forward_hook(lambda m,i,o: acts.__setitem__("a",o))
h2=model.backbone.conv_head.register_full_backward_hook(lambda m,gi,go: grads.__setitem__("g",go[0]))

def gradcam(x, cls):
    xt=torch.tensor(x[None]).to(DEV); xt.requires_grad_(True)
    model.zero_grad(); out=model(xt); out[0,cls].backward()
    A=acts["a"][0]; G=grads["g"][0]                       # (C,h,w)
    cam=F.relu((G.mean((1,2),keepdim=True)*A).sum(0))     # (h,w)
    cam=(cam-cam.min())/(cam.max()-cam.min()+1e-8)
    cam=F.interpolate(cam[None,None],size=(160,1000),mode="bilinear",align_corners=False)[0,0]
    sal=xt.grad[0].abs().mean(0).detach().cpu().numpy()   # (10000,) input saliency over time (mean ch)
    return cam.detach().cpu().numpy(), out.softmax(1)[0,cls].item(), sal

# pick 1 high-vote, correctly-predicted example per class
fig,axes=plt.subplots(2,3,figsize=(15,7))
for ci in range(6):
    cand=rec[(rec.vt>=10)&(rec[CLASS].to_numpy().argmax(1)==ci)]
    chosen=None
    for _,r in cand.head(40).iterrows():
        x=window(r)
        with torch.no_grad(): p=model(torch.tensor(x[None]).to(DEV)).softmax(1)[0]
        if int(p.argmax())==ci: chosen=(r,x); break
    ax=axes[ci//3,ci%3]
    if chosen is None: ax.set_title(f"{DISP[ci]}: no clean example"); ax.axis("off"); continue
    r,x=chosen; cam,conf,sal=gradcam(x,ci)
    ax.imshow(cam,aspect="auto",cmap="jet"); ax.set_title(f"{DISP[ci]}  (conf {conf:.2f})",fontsize=11)
    ax.set_ylabel("channel*10+tap (0=Fp1-F7 ... 159)"); ax.set_xlabel("time (0-50s)")
fig.suptitle("Grad-CAM on the EEG model — which image regions (channel-rows x time) drive each class",fontsize=13)
fig.tight_layout(); fig.savefig(XAI+"/eeg_gradcam_per_class.png",dpi=130); plt.close()
print("saved eeg_gradcam_per_class.png")

# learned front-end kernels (30 = 3 colors x 10 taps), abs+sum-to-1
W=model.to_image._w().detach().cpu().numpy()[:,0,:]      # (30,10)
fig,ax=plt.subplots(figsize=(8,5)); im=ax.imshow(W,aspect="auto",cmap="viridis")
ax.set_title("Learned EEG->image front-end kernels (30 filters x 10 taps, |w| sum-to-1)")
ax.set_xlabel("tap (within 10-sample / 50ms window)"); ax.set_ylabel("filter (color*10+idx)")
fig.colorbar(im); fig.tight_layout(); fig.savefig(XAI+"/eeg_frontend_kernels.png",dpi=130); plt.close()
print("saved eeg_frontend_kernels.png")
h1.remove(); h2.remove(); print("XAI_DONE")
