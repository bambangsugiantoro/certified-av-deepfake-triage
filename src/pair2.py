import sys,json,tarfile,subprocess,io,random,numpy as np,soundfile as sf,imageio_ffmpeg
M='/virtiofs/work/bambang/jisa/data/lavdf/LAV-DF/metadata.min.json';T='/virtiofs/work/bambang/jisa/data/lavdf/LAV-DF.tar'
m=json.load(open(M));byf={x['file']:x for x in m};random.seed(1)
print('orig examples',[x['original'] for x in m if x['original']][:3],flush=True)
ff=imageio_ffmpeg.get_ffmpeg_exe();tf=tarfile.open(T)
def aud(name,tag):
    open('/tmp/p_%s.mp4'%tag,'wb').write(tf.extractfile('LAV-DF/'+name).read())
    p=subprocess.run([ff,'-v','quiet','-i','/tmp/p_%s.mp4'%tag,'-vn','-t','10','-ac','1','-ar','16000','-f','wav','pipe:1'],capture_output=True).stdout
    return sf.read(io.BytesIO(p),dtype='float32')[0]
for label,cond in (('mv-only',lambda x:x['modify_video'] and not x['modify_audio']),('ma-only',lambda x:x['modify_audio'] and not x['modify_video'])):
    c=[x for x in m if x['split']=='test' and cond(x) and x['original']];random.shuffle(c);R=[];miss=0
    for x in c[:150]:
        try:
            a=aud(x['file'],'f');b=aud(x['original'],'o');n=min(len(a),len(b))
            if n<1600:continue
            a,b=a[:n],b[:n];F=np.fft.rfft(a,2*n)*np.conj(np.fft.rfft(b,2*n));cc=np.fft.irfft(F);cc=np.r_[cc[:8001],cc[-8000:]];cor=float(np.max(np.abs(cc))/(np.sqrt((a**2).sum()*(b**2).sum())+1e-9));rd=float(np.sqrt(np.mean((a-b)**2))/(np.sqrt(np.mean(b**2))+1e-9))
            R.append((cor,rd,abs(len(aud(x['file'],'f'))-len(aud(x['original'],'o')))/16000))
        except Exception as e: miss+=1
    R=np.array(R);print(label,'pairs',len(R),'missing',miss,'| corr median %.4f p10 %.4f | frac corr>0.99 %.3f | relRMSdiff median %.4f'%(np.median(R[:,0]),np.percentile(R[:,0],10),(R[:,0]>0.99).mean(),np.median(R[:,1])),flush=True)
