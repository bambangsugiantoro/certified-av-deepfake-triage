import numpy as np,pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression as LR
import sys;P=sys.argv[1]   # dir with lavdf_a_*/lavdf_b_* from av_extract2.py (e.g. out/), trailing slash
A=pd.read_csv(P+'lavdf_a_meta.csv');EA=np.load(P+'lavdf_a_emb.npy');B=pd.read_csv(P+'lavdf_b_meta.csv');EB=np.load(P+'lavdf_b_emb.npy')
A['ia']=range(len(A));B['ib']=range(len(B));M=A.merge(B[['file','ib']],on='file');print('n',len(M),'skipped',len(A)-len(M))
def auc(y,s):
    r=rankdata(s);n1=y.sum();return (r[y==1].sum()-n1*(n1+1)/2)/(n1*(len(y)-n1))
real=((M.mv==0)&(M.ma==0)).values;mvo=((M.mv==1)&(M.ma==0)).values;mao=((M.mv==0)&(M.ma==1)).values;tr=(M.split=='train').values;te=(M.split=='test').values
for name,E in (('orig',EA[M.ia.values]),('reenc',EB[M.ib.values])):
    X=(E-E[tr].mean(0))/(E[tr].std(0)+1e-6)
    for tgt,lab in (('ma-only vs real (trained ma-only)',mao),):
        m=tr&(real|mao);c=LR(C=0.01,max_iter=3000).fit(X[m],mao[m].astype(int));s=c.decision_function(X)
        k=te&(real|mao);print(name,'ma-only vs real AUC',round(auc(mao[k].astype(int),s[k]),3))
        k=te&(real|mvo);print(name,'LEAK: mv-only vs real AUC (audio probe trained on ma-only)',round(auc(mvo[k].astype(int),s[k]),3))
    m=tr&(real|mvo);c=LR(C=0.01,max_iter=3000).fit(X[m],mvo[m].astype(int));s=c.decision_function(X);k=te&(real|mvo)
    print(name,'audio probe trained on mv-only: mv-only vs real AUC',round(auc(mvo[k].astype(int),s[k]),3),flush=True)
