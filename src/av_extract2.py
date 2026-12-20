import sys,json,tarfile,subprocess,os,random,io,collections,numpy as np,pandas as pd,torch,soundfile as sf
import imageio_ffmpeg
from transformers import Wav2Vec2Model
TAR,OUT=sys.argv[1],sys.argv[2]; NS={'train':1200,'dev':400,'test':800}
m=json.load(open(sys.argv[3])); random.seed(0)
sel=[]
for sp,n in NS.items():
    g=collections.defaultdict(list)
    for x in m:
        if x['split']==sp: g[(x['modify_video'],x['modify_audio'])].append(x)
    for k,v in g.items(): sel+=random.sample(v,min(len(v),n//4))
print(len(sel),flush=True)
dev='cuda' if torch.cuda.is_available() else 'cpu'
mod=Wav2Vec2Model.from_pretrained('facebook/wav2vec2-base-960h').to(dev).eval()
ff=imageio_ffmpeg.get_ffmpeg_exe(); tf=tarfile.open(TAR); rows=[];E=[]
for i,x in enumerate(sel):
    try:
        b=tf.extractfile('LAV-DF/'+x['file']).read()
        open('/tmp/x.mp4','wb').write(b); subprocess.run([ff,'-y','-v','quiet','-i','/tmp/x.mp4','-vn','-t','10','-ac','1','-ar','16000','-c:a','aac','-b:a','48k','/tmp/x.m4a']); p=subprocess.run([ff,'-v','quiet','-i','/tmp/x.m4a','-ar','16000','-ac','1','-f','wav','pipe:1'],capture_output=True).stdout
        a,_=sf.read(io.BytesIO(p),dtype='float32'); a=(a-a.mean())/(a.std()+1e-7)
        with torch.no_grad(): hs=mod(torch.from_numpy(a)[None].to(dev),output_hidden_states=True).hidden_states
        e=torch.cat([hs[l][0].mean(0) for l in (3,6,9,12)]).cpu().numpy()
        E.append(e); rows.append(dict(file=x['file'],split=x['split'],mv=int(x['modify_video']),ma=int(x['modify_audio']),orig=x['original'],dur=x['duration']))
    except Exception as ex: print('skip',x['file'],repr(ex)[:80],flush=True)
    if i%200==0: print(i,flush=True)
np.save(OUT+'_emb.npy',np.array(E)); pd.DataFrame(rows).to_csv(OUT+'_meta.csv',index=False); print('DONE')
