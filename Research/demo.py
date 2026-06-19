#!/usr/bin/env python3
"""Integrated explainable-system demo: one EEG record -> prediction distribution + uncertainty +
branch contribution + Grad-CAM explanations (EEG & spectrogram). Saves one figure + prints a report."""
import os, sys, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F, timm
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
GP="/teamspace/studios/this_studio/Graduation Project"; DATA=GP+"/data"; EEG_CACHE=DATA+"/eeg_cache_18ch_200hz"
DEMO=GP+"/artifacts/Demo"; os.makedirs(DEMO,exist_ok=True)
CL=["seizure","lpd","gpd","lrda","grda","other"]; DISP=["Seizure","LPD","GPD","LRDA","GRDA","Other"]; VOTE=[f"{c}_vote" for c in CL]
SFREQ=200; WIN=10000; CLIP=1024; KEEP=list(range(0,8))+list(range(10,18)); BK="tf_efficientnetv2_b3.in1k"
DEV="cuda" if torch.cuda.is_available() else "cpu"; W_EEG,W_SPEC=0.72,0.28; NFFT,HOP,FMAX,GRID=512,50,40.0,(4,4)

class EEGToImage(nn.Module):
    def __init__(s):
        super().__init__(); s.k,s.n_color,s.n_per=10,3,10; s.conv=nn.Conv1d(1,30,10,stride=10,bias=False)
    def _w(s): w=s.conv.weight.abs(); return w/(w.sum(2,keepdim=True)+1e-8)
    def forward(s,x):
        B,C,T=x.shape; y=F.conv1d(x.reshape(B*C,1,T),s._w(),stride=10); Tn=y.shape[-1]
        return y.reshape(B,C,3,10,Tn).permute(0,2,1,3,4).reshape(B,3,C*10,Tn)
class VIPEEGNet(nn.Module):
    def __init__(s):
        super().__init__(); s.to_image=EEGToImage(); s.backbone=timm.create_model(BK,pretrained=False,num_classes=0,global_pool=""); s.drop=nn.Dropout(.5); s.head=nn.Linear(s.backbone.num_features,6)
    def forward(s,x):
        img=s.to_image(x)/127.5-1; fm=s.backbone.forward_features(img); w=fm.shape[-1]; return s.head(s.drop(fm[...,(w-1)//2:w//2+1].mean((2,3))))
class SpecNet(nn.Module):
    def __init__(s):
        super().__init__(); s.n_bins=int(round(FMAX*NFFT/SFREQ))+1; s.register_buffer("win",torch.hann_window(NFFT),persistent=False)
        s.backbone=timm.create_model(BK,pretrained=False,num_classes=0,global_pool="avg",in_chans=3); s.drop=nn.Dropout(.5); s.head=nn.Linear(s.backbone.num_features,6)
    def _spec(s,x):
        B,C,T=x.shape; sig=x/255*(2*CLIP)-CLIP; st=torch.stft(sig.reshape(B*C,T),NFFT,HOP,window=s.win.to(sig.dtype),center=True,return_complex=True)
        mag=torch.log1p(st.abs()[:,:s.n_bins,:]); Fb,Tn=mag.shape[-2:]; mag=mag.reshape(B,C,Fb,Tn); m=mag.mean((1,2,3),keepdim=True); sd=mag.std((1,2,3),keepdim=True)+1e-6; mag=(mag-m)/sd
        gh,gw=GRID; mag=mag.reshape(B,gh,gw,Fb,Tn).permute(0,1,3,2,4).reshape(B,1,gh*Fb,gw*Tn); return mag.repeat(1,3,1,1)
    def forward(s,x):
        with torch.cuda.amp.autocast(enabled=False): img=s._spec(x.float())
        s._img=img; return s.head(s.drop(s.backbone(img)))

eeg=VIPEEGNet(); eeg.load_state_dict(torch.load(GP+"/Checkpoints/VIPEEGNet_Stage2Fix_v1/fold0_best_stage2.pt",map_location="cpu")); eeg.eval().to(DEV)
spec=SpecNet(); spec.load_state_dict(torch.load(GP+"/Checkpoints/Spectrogram_v1/fold0_best_stage2.pt",map_location="cpu")); spec.eval().to(DEV)
df=pd.read_csv(DATA+"/folds.csv"); keys=["eeg_id"]+VOTE; rec=df.drop_duplicates(keys).reset_index(drop=True).copy()
RAW=rec[VOTE].to_numpy(np.float32); rec["vt"]=RAW.sum(1).astype(int); rec[CL]=RAW/np.clip(RAW.sum(1,keepdims=True),1e-7,None)
offm=df.groupby(keys)["eeg_label_offset_seconds"].apply(lambda s: sorted(set(int(round(x)) for x in s))).to_dict()
def window(r):
    o=offm[tuple(r[k] for k in keys)]; off=o[len(o)//2]; arr=np.load(f"{EEG_CACHE}/{int(r.eeg_id)}.npy"); T=arr.shape[1]; st=max(0,min(int(off*SFREQ),max(0,T-WIN)))
    w=np.asarray(arr[:,st:st+WIN],np.float32);
    if w.shape[1]<WIN: w=np.pad(w,((0,0),(0,WIN-w.shape[1])),mode="edge")
    w=w[KEEP]; x=np.clip(w,-CLIP,CLIP).copy(); w2=x.copy(); x[4:8]=w2[12:16];x[8:12]=w2[4:8];x[12:16]=w2[8:12]
    return ((x+CLIP)/(2*CLIP)*255).astype(np.float32), w
def gcam(model,x,cls,size):
    acts={};grads={}; h1=model.backbone.conv_head.register_forward_hook(lambda m,i,o:acts.__setitem__("a",o)); h2=model.backbone.conv_head.register_full_backward_hook(lambda m,gi,go:grads.__setitem__("g",go[0]))
    xt=torch.tensor(x[None]).to(DEV); model.zero_grad(); out=model(xt); out[0,cls].backward(); A=acts["a"][0]; G=grads["g"][0]
    cam=F.relu((G.mean((1,2),keepdim=True)*A).sum(0)); cam=(cam-cam.min())/(cam.max()-cam.min()+1e-8)
    cam=F.interpolate(cam[None,None],size=size,mode="bilinear")[0,0].detach().cpu().numpy(); h1.remove();h2.remove(); return cam

# pick a confident high-vote LRDA example (asymmetry story)
ci=int(sys.argv[1]) if len(sys.argv)>1 else 3
r=rec[(rec.vt>=14)&(rec[CL].to_numpy().argmax(1)==ci)].iloc[0]
x,raw=window(r)
with torch.no_grad():
    pe=eeg(torch.tensor(x[None]).to(DEV)).softmax(1)[0].cpu().numpy(); ps=spec(torch.tensor(x[None]).to(DEV)).softmax(1)[0].cpu().numpy()
pf=W_EEG*pe+W_SPEC*ps; pf=pf/pf.sum(); pred=int(pf.argmax()); conf=float(pf[pred]); ent=float(-(pf*np.log(pf+1e-9)).sum())
unc="LOW" if ent<0.6 else ("MEDIUM" if ent<1.1 else "HIGH"); true=int(rec.loc[r.name,CL].to_numpy().argmax() if False else np.argmax([r[c] for c in CL]))
cam_e=gcam(eeg,x,pred,(160,1000)); cam_s=gcam(spec,x,pred,spec._img.shape[-2:]); img_s=spec._img[0,0].detach().cpu().numpy()

print("="*60); print(f"DEMO record eeg_id={int(r.eeg_id)}  true={DISP[true]}  votes={int(r.vt)}")
print(f"PREDICTION: {DISP[pred]}  conf={conf:.2f}  uncertainty={unc} (entropy {ent:.2f})")
print("distribution:", {DISP[i]:round(float(pf[i]),3) for i in range(6)})
print(f"branch contribution: EEG {W_EEG}  Spectrogram {W_SPEC}")
print("="*60)
fig=plt.figure(figsize=(15,8))
ax1=fig.add_subplot(2,3,1); [ax1.plot(raw[c]+c*300,lw=.4) for c in range(0,16,2)]; ax1.set_title("Raw EEG (every 2nd channel, 50s)"); ax1.set_yticks([])
ax2=fig.add_subplot(2,3,2); xs=np.arange(6); ax2.bar(xs-.2,pe,.2,label="EEG"); ax2.bar(xs,ps,.2,label="Spec"); ax2.bar(xs+.2,pf,.2,label="Fused",color="k")
ax2.set_xticks(xs); ax2.set_xticklabels(DISP,rotation=45,fontsize=8); ax2.legend(fontsize=8); ax2.set_title(f"Prediction: {DISP[pred]} ({conf:.2f}), uncertainty={unc}")
ax3=fig.add_subplot(2,3,3); ax3.barh(["EEG","Spectrogram"],[W_EEG,W_SPEC],color=["tab:blue","tab:orange"]); ax3.set_title("Branch contribution (fusion weights)")
ax4=fig.add_subplot(2,3,4); ax4.imshow(cam_e,aspect="auto",cmap="jet"); ax4.set_title("EEG Grad-CAM (channel x time)"); ax4.set_xlabel("time"); ax4.set_ylabel("ch*10+tap")
ax5=fig.add_subplot(2,3,5); ax5.imshow(img_s,aspect="auto",cmap="gray"); ax5.imshow(cam_s,aspect="auto",cmap="jet",alpha=.5); ax5.set_title("Spectrogram Grad-CAM (freq x time)")
ax6=fig.add_subplot(2,3,6); ax6.axis("off"); ax6.text(0,.5,f"True: {DISP[true]} ({int(r.vt)} votes)\nPred: {DISP[pred]}  conf {conf:.2f}\nUncertainty: {unc}\n\nEEG branch: {W_EEG}\nSpec branch: {W_SPEC}\n\nEvidence:\n- EEG channel/time heatmap (lower-left)\n- spectrogram freq/time (lower-mid)",fontsize=11,va="center")
fig.suptitle("Explainable Multi-View HMS Demo — prediction + uncertainty + branch contribution + XAI",fontsize=13); fig.tight_layout()
fig.savefig(DEMO+f"/demo_{DISP[pred]}.png",dpi=130); plt.close(); print("saved demo figure to",DEMO)
