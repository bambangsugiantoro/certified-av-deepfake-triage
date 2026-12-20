import sys,json,tarfile,random,collections,subprocess,io,numpy as np,pandas as pd,torch,cv2,soundfile as sf,imageio_ffmpeg
from transformers import AutoModel,Wav2Vec2Model
TAR,OUT,MJ=sys.argv[1],sys.argv[2],sys.argv[3]; NS={'train':1200,'dev':400,'test':800}
m=json.load(open(MJ)); random.seed(0); sel=[]
for sp,n in NS.items():
    g=collections.defaultdict(list)
    for x in m:
        if x['split']==sp: g[(x['modify_video'],x['modify_audio'])].append(x)
    for k,v in g.items(): sel+=random.sample(v,min(len(v),n//4))
have={x['file'] for x in sel}; random.seed(1); g=collections.defaultdict(list)
for x in m:
    if x['split']=='test' and x['file'] not in have: g[(x['modify_video'],x['modify_audio'])].append(x)
for k,v in g.items(): sel+=random.sample(v,300)
print('selected',len(sel),flush=True)
dev='cuda' if torch.cuda.is_available() else 'cpu'
vm=AutoModel.from_pretrained('facebook/dinov2-small').to(dev).eval()
am=Wav2Vec2Model.from_pretrained('facebook/wav2vec2-base-960h').to(dev).eval()
FF=imageio_ffmpeg.get_ffmpeg_exe()
mu=np.array([0.485,0.456,0.406],'f');sd=np.array([0.229,0.224,0.225],'f')
cas=[cv2.CascadeClassifier(cv2.data.haarcascades+n) for n in ('haarcascade_frontalface_alt2.xml','haarcascade_frontalface_default.xml','haarcascade_profileface.xml')]
def prep(img): return ((cv2.resize(img,(224,224)).astype('f')/255-mu)/sd).transpose(2,0,1)
def detect(f):
    H,W=f.shape[:2];s=640/W;g=cv2.equalizeHist(cv2.cvtColor(cv2.resize(f,(640,int(H*s))),cv2.COLOR_BGR2GRAY))
    for c,mn in ((cas[0],3),(cas[1],3),(cas[2],3)):
        r=c.detectMultiScale(g,1.05,mn,minSize=(30,30))
        if len(r)>0:
            x,y,w,h=max(r,key=lambda b:b[2]*b[3]);return [int(v/s) for v in (x,y,w,h)]
    return None
def crops(f):
    H,W=f.shape[:2];b=detect(f);ok=b is not None
    if ok:x,y,w,h=b
    else:w=h=int(min(H,W)*0.6);x=(W-w)//2;y=(H-h)//2
    cx,cy=x+w/2,y+h/2;S=int(min(max(w,h)*1.4,min(H,W)));x0=int(max(0,min(W-S,cx-S/2)));y0=int(max(0,min(H-S,cy-S/2)))
    face=f[y0:y0+S,x0:x0+S];mouth=face[S//2:,int(S*0.15):int(S*0.85)]
    return cv2.cvtColor(face,cv2.COLOR_BGR2RGB),cv2.cvtColor(mouth,cv2.COLOR_BGR2RGB),ok
def audio(path):
    p=subprocess.run([FF,'-v','quiet','-i',path,'-vn','-t','10','-ac','1','-ar','16000','-f','wav','pipe:1'],capture_output=True).stdout
    w=sf.read(io.BytesIO(p),dtype='float32')[0];w=(w-w.mean())/(w.std()+1e-7)
    with torch.no_grad():hs=am(torch.from_numpy(w)[None].to(dev),output_hidden_states=True).hidden_states
    return torch.cat([hs[l][0].mean(0) for l in (3,6,9,12)]).cpu().numpy()
tf=tarfile.open(TAR);EA=[];EV=[];rows=[]
for i,x in enumerate(sel):
    try:
        open('/tmp/v.mp4','wb').write(tf.extractfile('LAV-DF/'+x['file']).read())
        a=audio('/tmp/v.mp4')
        cap=cv2.VideoCapture('/tmp/v.mp4');n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));F=[];Mo=[];oks=[]
        for j in np.linspace(0,n-2,8).astype(int):
            cap.set(cv2.CAP_PROP_POS_FRAMES,int(j));okf,f=cap.read()
            if okf: fa,mo,o=crops(f);F.append(prep(fa));Mo.append(prep(mo));oks.append(o)
        cap.release()
        with torch.no_grad(): h=vm(pixel_values=torch.from_numpy(np.stack(F+Mo)).to(dev)).last_hidden_state
        k=len(F);hf,hm=h[:k],h[k:]
        v=torch.cat([hf[:,0].mean(0),hf[:,1:].mean(1).mean(0),hm[:,0].mean(0),hm[:,1:].mean(1).mean(0),hm[:,0].std(0)]).cpu().numpy()
        EA.append(a);EV.append(v);rows.append(dict(file=x['file'],split=x['split'],mv=int(x['modify_video']),ma=int(x['modify_audio']),det=float(np.mean(oks))))
    except Exception as ex: print('skip',x['file'],repr(ex)[:80],flush=True)
    if i%300==0: print(i,flush=True)
np.save(OUT+'_a3.npy',np.array(EA));np.save(OUT+'_v3.npy',np.array(EV));pd.DataFrame(rows).to_csv(OUT+'_m3.csv',index=False);print('DONE n',len(rows),'detect-rate',pd.DataFrame(rows).det.mean())
