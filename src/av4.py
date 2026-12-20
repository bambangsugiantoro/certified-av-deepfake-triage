# av4.py: visual features with MTCNN face detector (E5). Same clip order/files as av3 output; audio features reused.
import sys,tarfile,numpy as np,pandas as pd,torch,cv2
from transformers import AutoModel
from facenet_pytorch import MTCNN
TAR,PREV,OUT=sys.argv[1],sys.argv[2],sys.argv[3]   # PREV=prefix of av3 outputs, OUT=new prefix
M=pd.read_csv(PREV+'_m3.csv');dev='cuda' if torch.cuda.is_available() else 'cpu'
vm=AutoModel.from_pretrained('facebook/dinov2-small').to(dev).eval()
det=MTCNN(keep_all=True,device=dev,thresholds=[0.6,0.7,0.7],min_face_size=40)
mu=np.array([0.485,0.456,0.406],'f');sd=np.array([0.229,0.224,0.225],'f')
prep=lambda img:((cv2.resize(img,(224,224)).astype('f')/255-mu)/sd).transpose(2,0,1)
def crops(f):
    H,W=f.shape[:2];rgb=cv2.cvtColor(f,cv2.COLOR_BGR2RGB);b,p=det.detect(rgb);ok=False
    if b is not None:
        k=[i for i in range(len(b)) if p[i] is not None and p[i]>=0.9]
        if k:
            i=max(k,key=lambda i:(b[i][2]-b[i][0])*(b[i][3]-b[i][1]));x0_,y0_,x1_,y1_=b[i];x,y,w,h=x0_,y0_,x1_-x0_,y1_-y0_;ok=True
    if not ok:w=h=int(min(H,W)*0.6);x=(W-w)//2;y=(H-h)//2
    cx,cy=x+w/2,y+h/2;S=int(min(max(w,h)*1.4,min(H,W)));x0=int(max(0,min(W-S,cx-S/2)));y0=int(max(0,min(H-S,cy-S/2)))
    face=f[y0:y0+S,x0:x0+S];mouth=face[S//2:,int(S*0.15):int(S*0.85)]
    return cv2.cvtColor(face,cv2.COLOR_BGR2RGB),cv2.cvtColor(mouth,cv2.COLOR_BGR2RGB),ok
tf=tarfile.open(TAR);EV=[];dr=[]
for i,fn in enumerate(M.file):
    F=[];Mo=[];oks=[]
    try:
        open('/tmp/v4.mp4','wb').write(tf.extractfile('LAV-DF/'+fn).read())
        cap=cv2.VideoCapture('/tmp/v4.mp4');n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        for j in np.linspace(0,n-2,8).astype(int):
            cap.set(cv2.CAP_PROP_POS_FRAMES,int(j));okf,f=cap.read()
            if okf:fa,mo,o=crops(f);F.append(prep(fa));Mo.append(prep(mo));oks.append(o)
        cap.release()
        with torch.no_grad():h=vm(pixel_values=torch.from_numpy(np.stack(F+Mo)).to(dev)).last_hidden_state
        k=len(F);hf,hm=h[:k],h[k:]
        v=torch.cat([hf[:,0].mean(0),hf[:,1:].mean(1).mean(0),hm[:,0].mean(0),hm[:,1:].mean(1).mean(0),hm[:,0].std(0)]).cpu().numpy()
    except Exception as ex:
        print('FAIL',fn,repr(ex)[:80],flush=True);v=np.full(EV[-1].shape if EV else 1920,np.nan,'f');oks=[False]
    EV.append(v);dr.append(float(np.mean(oks)))
    if i%300==0:print(i,flush=True)
EV=np.array(EV);bad=np.isnan(EV).any(1);print('failed',int(bad.sum()))
M['det']=dr;np.save(OUT+'_v3.npy',EV);M.to_csv(OUT+'_m3.csv',index=False)
import os;a=PREV+'_a3.npy'
if not os.path.exists(OUT+'_a3.npy'):os.symlink(a,OUT+'_a3.npy')
print('DONE n',len(M),'mtcnn detect-rate',M.det.mean())
