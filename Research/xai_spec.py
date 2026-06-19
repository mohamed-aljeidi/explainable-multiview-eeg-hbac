#!/usr/bin/env python3
"""XAI for the spectrogram anchor model: Grad-CAM over the log-STFT image (which frequency x time
regions drive each class) shown alongside the input spectrogram. Saves to artifacts/XAI/."""
import os, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F, timm
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
GP="/teamspace/studios/this_studio/Graduation Project"; DATA=GP+"/data"; EEG_CACHE=DATA+"/eeg_cache_18ch_200hz"
CKPT=GP+"/Checkpoints/Spectrogram_v1/fold0_best_stage2.pt"; XAI=GP+"/artifacts/XAI"; os.makedirs(XAI,exist_ok=True)
CLASS=["seizure","lpd","gpd","lrda","grda","other"]; VOTE=[f"{c}_vote" for c in CLASS]
DISP=["Seizure","LPD","GPD","LRDA","GRDA","Other"]
SFREQ=200; WIN=10000; CLIP=1024; KEEP=list(range(0,8))+list(range(10,18)); BACKBONE="tf_efficientnetv2_b3.in1k"
NFFT=512; HOP=50; FMAX=40.0; GRID=(4,4); DEV="cuda" if torch.cuda.is_available() else "cpu"

class SpectrogramNet(nn.Module):
    def __init__(s):
        super().__init__(); s.n_fft,s.hop,s.grid=NFFT,HOP,GRID; s.n_bins=int(round(FMAX*NFFT/SFREQ))+1
        s.register_buffer("win",torch.hann_window(NFFT),persistent=False)
        s.backbone=timm.create_model(BACKBONE,pretrained=False,num_classes=0,global_pool="avg",in_chans=3)
        s.drop=nn.Dropout(0.5); s.head=nn.Linear(s.backbone.num_features,6)
    def _spec(s,x):
        B,C,T=x.shape; sig=x/255.0*(2*CLIP)-CLIP
        st=torch.stft(sig.reshape(B*C,T),n_fft=s.n_fft,hop_length=s.hop,window=s.win.to(sig.dtype),center=True,return_complex=True)
        mag=torch.log1p(st.abs()[:,:s.n_bins,:]); Fb,Tn=mag.shape[-2],mag.shape[-1]; mag=mag.reshape(B,C,Fb,Tn)
        m=mag.mean((1,2,3),keepdim=True); sd=mag.std((1,2,3),keepdim=True)+1e-6; mag=(mag-m)/sd
        gh,gw=s.grid; mag=mag.reshape(B,gh,gw,Fb,Tn).permute(0,1,3,2,4).reshape(B,1,gh*Fb,gw*Tn); return mag.repeat(1,3,1,1)
    def forward(s,x):
        with torch.cuda.amp.autocast(enabled=False): img=s._spec(x.float())
        s._img=img; return s.head(s.drop(s.backbone(img)))

model=SpectrogramNet(); model.load_state_dict(torch.load(CKPT,map_location="cpu")); model.eval().to(DEV); print("loaded",CKPT)
df=pd.read_csv(DATA+"/folds.csv"); keys=["eeg_id"]+VOTE
rec=df.drop_duplicates(keys).reset_index(drop=True).copy()
RAW=rec[VOTE].to_numpy(np.float32); rec["vt"]=RAW.sum(1).astype(int); rec[CLASS]=RAW/np.clip(RAW.sum(1,keepdims=True),1e-7,None)
offm=df.groupby(keys)["eeg_label_offset_seconds"].apply(lambda s: sorted(set(int(round(x)) for x in s))).to_dict()
def window(r):
    o=offm[tuple(r[k] for k in keys)]; off=o[len(o)//2]
    arr=np.load(f"{EEG_CACHE}/{int(r.eeg_id)}.npy"); T=arr.shape[1]; st=max(0,min(int(off*SFREQ),max(0,T-WIN)))
    w=np.asarray(arr[:,st:st+WIN],np.float32)
    if w.shape[1]<WIN: w=np.pad(w,((0,0),(0,WIN-w.shape[1])),mode="edge")
    w=w[KEEP]; x=np.clip(w,-CLIP,CLIP).copy(); w2=x.copy(); x[4:8]=w2[12:16]; x[8:12]=w2[4:8]; x[12:16]=w2[8:12]
    return ((x+CLIP)/(2*CLIP)*255.0).astype(np.float32)
acts={}; grads={}
model.backbone.conv_head.register_forward_hook(lambda m,i,o: acts.__setitem__("a",o))
model.backbone.conv_head.register_full_backward_hook(lambda m,gi,go: grads.__setitem__("g",go[0]))
def gradcam(x,cls):
    xt=torch.tensor(x[None]).to(DEV); model.zero_grad(); out=model(xt); H,W=model._img.shape[-2:]; out[0,cls].backward()
    A=acts["a"][0]; G=grads["g"][0]; cam=F.relu((G.mean((1,2),keepdim=True)*A).sum(0))
    cam=(cam-cam.min())/(cam.max()-cam.min()+1e-8)
    cam=F.interpolate(cam[None,None],size=(H,W),mode="bilinear",align_corners=False)[0,0].detach().cpu().numpy()
    return model._img[0,0].detach().cpu().numpy(), cam, out.softmax(1)[0,cls].item()
fig,axes=plt.subplots(2,3,figsize=(15,7))
for ci in range(6):
    cand=rec[(rec.vt>=10)&(rec[CLASS].to_numpy().argmax(1)==ci)]; chosen=None
    for _,r in cand.head(40).iterrows():
        x=window(r)
        with torch.no_grad(): p=model(torch.tensor(x[None]).to(DEV)).softmax(1)[0]
        if int(p.argmax())==ci: chosen=(r,x); break
    ax=axes[ci//3,ci%3]
    if chosen is None: ax.set_title(f"{DISP[ci]}: none"); ax.axis("off"); continue
    r,x=chosen; img,cam,conf=gradcam(x,ci)
    ax.imshow(img,aspect="auto",cmap="gray"); ax.imshow(cam,aspect="auto",cmap="jet",alpha=0.5)
    ax.set_title(f"{DISP[ci]} (conf {conf:.2f})",fontsize=11); ax.set_xlabel("time"); ax.set_ylabel("freq-grid rows (0-40Hz x4)")
fig.suptitle("Grad-CAM on the spectrogram model — frequency x time regions driving each class (overlay on log-STFT)",fontsize=13)
fig.tight_layout(); fig.savefig(XAI+"/spec_gradcam_per_class.png",dpi=130); plt.close(); print("saved spec_gradcam_per_class.png\nXAI_DONE")
