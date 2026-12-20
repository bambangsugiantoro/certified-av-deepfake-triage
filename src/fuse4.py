# fuse4.py: baselines (E4), ablation (E5-lite), CI + m/alpha sweeps (E7). CPU only. Reads features from av3.py.
import sys,numpy as np,pandas as pd
from scipy.stats import beta,rankdata
from sklearn.linear_model import LogisticRegression as LR
B=sys.argv[1] if len(sys.argv)>1 else '/virtiofs/work/bambang/SIViP/av/lavdf_a'
M=pd.read_csv(B+'_m3.csv');EA=np.load(B+'_a3.npy');EV=np.load(B+'_v3.npy')
print('n',len(M),'EA',EA.shape,'EV',EV.shape,'det',round(M.det.mean(),3),flush=True)
z=lambda E,tr:(E-E[tr].mean(0))/(E[tr].std(0)+1e-6)
tr=(M.split=='train').values;dv=(M.split=='dev').values;te=(M.split=='test').values
real=((M.mv==0)&(M.ma==0)).values;mvo=((M.mv==1)&(M.ma==0)).values;mao=((M.mv==0)&(M.ma==1)).values;both=((M.mv==1)&(M.ma==1)).values
def auc(y,s):
    r=rankdata(s);n1=y.sum();return (r[y==1].sum()-n1*(n1+1)/2)/(n1*(len(y)-n1))
fit=lambda X,y:LR(C=0.01,max_iter=3000).fit(X[tr],y[tr]).decision_function(X)
XA=z(EA,tr);d=EV.shape[1]//5
sl={'vis_all':slice(0,EV.shape[1]),'vis_face':slice(0,2*d),'vis_mouth':slice(2*d,5*d)}
SC={}
SC['aud']=fit(XA,M.ma.values)
for k,s in sl.items():
    XV=z(EV[:,s],tr);SC[k]=fit(XV,M.mv.values)
zs=lambda s:(s-s[dv].mean())/s[dv].std()
a,v=zs(SC['aud']),zs(SC['vis_all'])
SC['mean']=(a+v)/2;SC['max']=np.maximum(a,v)
Z=np.c_[SC['aud'],SC['vis_all']];Z=Z/Z[dv].std(0);y=(~real).astype(int)
SC['stack']=LR(C=1).fit(Z[dv],y[dv]).decision_function(Z)
print('--- ablation AUC (test): mv-only vs real | ma-only vs real | both vs real',flush=True)
for n,s in SC.items():
    r=[]
    for c in (mvo,mao,both):
        k=te&(real|c);r.append(auc(c[k].astype(int),s[k]))
    print(f'{n:10s}',' '.join(f'{x:.3f}' for x in r),flush=True)
def thr(c,al,d=0.05):
    c=np.sort(c)[::-1];m=len(c);kk=-1
    for j in range(m):
        if beta.ppf(1-d,j+1,m-j)<=al:kk=j
        else:break
    return np.inf if kk<0 else c[kk]
def emp(c,al):  # uncertified empirical-quantile threshold (no CP)
    return np.quantile(c,1-al)
def wilson(k,n,zc=1.96):
    p=k/n;den=1+zc**2/n;ce=(p+zc**2/(2*n))/den;h=zc*np.sqrt(p*(1-p)/n+zc**2/(4*n*n))/den;return ce-h,ce+h
rng=np.random.default_rng(0);re_=np.where(te&real)[0]
F={'mv-only':np.where(te&mvo)[0],'ma-only':np.where(te&mao)[0],'both':np.where(te&both)[0]}
print('n test reals',len(re_),{k:len(v) for k,v in F.items()},flush=True)
R=500
print('--- sweep: CP-certified vs empirical-quantile (uncertified). TPR mean [2.5,97.5 pct over splits], overrun [Wilson CI], abstain',flush=True)
for al in (0.10,0.05,0.01):
    for m in (59,100,200,300):
        if m>=len(re_)-50:continue
        for n in ('aud','vis_all','mean','max','stack'):
            s=SC[n];out={}
            for kind in ('cp','emp'):
                tp={q:[] for q in F};ov=0;ab=0
                rg=np.random.default_rng(1)
                for r in range(R):
                    p=rg.permutation(re_);c=s[p[:m]];t=thr(c,al) if kind=='cp' else emp(c,al)
                    ev=s[p[m:]];ov+=((ev>t).mean()>al);ab+=np.isinf(t)
                    for q,ix in F.items():tp[q].append((s[ix]>t).mean())
                out[kind]=(tp,ov,ab)
            for kind in ('cp','emp'):
                tp,ov,ab=out[kind];lo,hi=wilson(ov,R)
                t1=np.mean(tp['mv-only']);q=np.percentile(tp['mv-only'],[2.5,97.5])
                print(f'a={al:.2f} m={m:3d} {n:8s} {kind}: TPR(mv)={t1:.3f}[{q[0]:.3f},{q[1]:.3f}] TPR(ma)={np.mean(tp["ma-only"]):.3f} TPR(both)={np.mean(tp["both"]):.3f} overrun={ov/R:.3f}[{lo:.3f},{hi:.3f}] abstain={ab/R:.2f}',flush=True)
print('--- B7: Platt-calibrated probability threshold p>=1-alpha (no CP), FPR on test reals and TPR(mv-only)',flush=True)
for n in ('aud','vis_all','stack'):
    s=SC[n];pl=LR(C=1e6).fit(s[dv][:,None],y[dv]);pr=pl.predict_proba(s[:,None])[:,1]
    for al in (0.10,0.05):
        t=pr>=1-al;print(f'{n:8s} a={al:.2f} FPR={t[re_].mean():.3f} TPR(mv)={t[F["mv-only"]].mean():.3f}',flush=True)
