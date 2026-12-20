import sys,tarfile,subprocess,numpy as np,pandas as pd,imageio_ffmpeg
from scipy.stats import rankdata
TAR,META,OUT=sys.argv[1:4]
FF=imageio_ffmpeg.get_ffmpeg_exe();m=pd.read_csv(META);tf=tarfile.open(TAR);R=[]
for k,x in m.iterrows():
    open('/tmp/s.mp4','wb').write(tf.extractfile('LAV-DF/'+x['file']).read())
    p=subprocess.run([FF,'-v','quiet','-i','/tmp/s.mp4','-vn','-ac','1','-ar','16000','-f','f32le','pipe:1'],capture_output=True).stdout
    a=np.frombuffer(p,dtype=np.float32)
    if len(a)<3200: continue
    ab=np.abs(a);r={'file':x['file'],'mv':x['mv'],'ma':x['ma'],'n':len(a)}
    for t in (1e-4,1e-3,1e-2):
        i=np.argmax(ab>=t) if (ab>=t).any() else len(a);r['lead_%g'%t]=i/16000
    r['rms100']=float(np.sqrt((a[:1600]**2).mean()));r['rms_all']=float(np.sqrt((a**2).mean()))
    r['rms_last100']=float(np.sqrt((a[-1600:]**2).mean()));R.append(r)
    if k%200==0:print(k,flush=True)
d=pd.DataFrame(R);d.to_csv(OUT,index=False)
def auc(y,s):
    r=rankdata(s);n1=y.sum();return (r[y==1].sum()-n1*(n1+1)/2)/(n1*(len(y)-n1))
real=d[(d.mv==0)&(d.ma==0)]
for nm,c in (('mv-only',(d.mv==1)&(d.ma==0)),('ma-only',(d.mv==0)&(d.ma==1)),('both',(d.mv==1)&(d.ma==1))):
    f=d[c];z=pd.concat([real,f]);y=np.r_[np.zeros(len(real)),np.ones(len(f))]
    print(nm,len(f),'AUC(vs real):',{k:round(auc(y,z[k].values),3) for k in ['lead_0.0001','lead_0.001','lead_0.01','rms100','rms_last100','rms_all','n']})
print(d.groupby(['mv','ma'])[['lead_0.0001','lead_0.001','lead_0.01','rms100']].median())
