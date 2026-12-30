# read-only: recompute the household splits; prints CSV to stdout, writes no file
import sys; sys.path.insert(0,'.')
import numpy as np, pandas as pd
from leakage.data import household_split, regression_targets, week_rank
ds,load,cat,labels,mode=sys.argv[1:6]; labels=labels.split(',')
seeds=range(100,110) if mode=='h' else range(0,20)
L=pd.read_hdf('data/'+load); C=pd.read_hdf('data/'+cat).drop_duplicates('Household').set_index('Household')
hh0=L.index.get_level_values('Household').astype(int).to_numpy()
wk=week_rank(L.index.get_level_values('Year_Week'))
V=L.to_numpy(dtype='float32'); X=V.reshape(len(V),7,-1)
T=regression_targets(X,hh0,wk,'next_day') if mode=='h' else np.zeros((len(V),1),'float32')
for lab in labels:
    c=pd.to_numeric(C[lab],errors='coerce').fillna(-1).astype(int); c=c[c>=0]
    k=np.isin(hh0,c.index.values); hh=hh0[k]; t=T[k]
    y=c.loc[hh].map({v:i for i,v in enumerate(np.sort(c.unique()))}).to_numpy()
    for s in seeds:
        sp=household_split(np.arange(len(hh))[:,None],y,hh,s,public_size=0.2,t=t)
        n=[len(np.unique(h)) for h in (sp.hh_train,sp.hh_val,sp.hh_test,sp.hh_public)]
        w=[len(h) for h in (sp.hh_train,sp.hh_val,sp.hh_test,sp.hh_public)]
        tv=nk=''
        if mode=='h':
            mu,sd=np.nanmean(sp.t_train,axis=0),np.nanstd(sp.t_train,axis=0)+1e-8
            a=(sp.t_test-mu)/sd; a=a[~np.isnan(a).any(axis=1)]
            tv=float(((a-a.mean(axis=0))**2).mean()); nk=len(a)
        print(ds,lab,s,sp.n_classes,*n,*w,nk,tv,float(np.bincount(sp.y_test).max()/len(sp.y_test)),sep=',')
