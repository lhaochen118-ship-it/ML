import numpy as np, pandas as pd, json
from scipy.optimize import minimize, linprog, LinearConstraint
from pathlib import Path
from time import perf_counter
ROOT=Path(__file__).resolve().parent
P=np.array([.10,.15,.25,.50]); N=P[::-1].copy(); D=4
NS=12000; NT=12000; SEEDS=range(12); DELTA=.05

def transport(a,b,rng):
    a=a.copy(); b=b.copy(); z=np.zeros((D,D)); iorder=rng.permutation(D); jorder=rng.permutation(D); i=j=0
    while i<D and j<D:
        r,c=iorder[i],jorder[j]; v=min(a[r],b[c]); z[r,c]=v; a[r]-=v;b[c]-=v
        if a[r]<1e-12:i+=1
        if b[c]<1e-12:j+=1
    return z

def law(rng):
    return np.stack([.5*(.15*np.outer(a,a)+.85*transport(a,a,rng)) for a in (N,P)])

def sample(law,n,rng):return rng.multinomial(n,law.ravel()).reshape(2,D,D)

def matrices(w,cal,kind='all', exact=False):
    # q = positive empirical mass per cell. Constraints on BOTH class moments.
    masks=[]; lo=[]; hi=[]
    for axis in range(2 if kind=='all' else 1):
        for k in range(D):
            m=np.zeros((D,D)); (m[k,:] if axis==0 else m[:,k])[:]=1; masks.append(m.ravel())
    A=np.array(masks); B=[]; L=[]; U=[]
    m=2*len(A); eps=0 if exact else np.sqrt(np.log(4*m/DELTA)/(2*NS))+np.sqrt(np.log(4*m/DELTA)/(2*NT))
    for a in A:
        pos=a@cal[1].ravel()/NS; neg=a@cal[0].ravel()/NS; mass=a@w
        B.append(a);L.append(max(0,pos-eps,mass-neg-eps));U.append(min(mass,pos+eps,mass-neg+eps))
    return np.array(B),np.array(L),np.array(U),eps

def repair(w,b,A,L,U,reference=None):
    # Inference sees only counts of X, never target labels.
    keep=w>0; ww=w[keep]; bb=b[keep]; a=A[:,keep]; ref=bb if reference is None else reference[keep]
    if np.any(L>U+1e-10):return b.copy(),0.,'infeasible'
    C=np.r_[a,-a]; d=np.r_[U,-L]; bounds=list(zip(np.zeros(len(ww)),ww))
    feas=linprog(np.zeros(len(ww)),A_ub=C,b_ub=d,bounds=bounds,method='highs')
    if not feas.success:return b.copy(),0.,'infeasible'
    f=lambda q: np.sum((q-ww*ref)**2/ww)
    jac=lambda q: 2*(q/ww-ref)
    s=minimize(f,feas.x,jac=jac,bounds=bounds,constraints=[LinearConstraint(a,L,U)],method='SLSQP',options={'ftol':1e-12,'maxiter':300})
    if not s.success or max(np.max(L-a@s.x),np.max(a@s.x-U))>1e-7:return b.copy(),0.,'solver_failure'
    p=b.copy();p[keep]=np.clip(s.x/ww,0,1)
    # Actual worst-case empirical Brier improvement against b, independent of optimizer accuracy.
    v=linprog(2*(p[keep]-bb),A_ub=C,b_ub=d,bounds=bounds,method='highs')
    if not v.success:return b.copy(),0.,'solver_failure'
    cert=float(np.dot(ww,bb**2-p[keep]**2)+v.fun)
    return p,cert,'ok'

def run():
    out=[]; start=perf_counter()
    for scenario in ['iid','coupling_shift','mild_moment_shift','label_flip']:
        for seed in SEEDS:
            rng=np.random.default_rng(seed+3400); source=law(rng); target=law(rng)
            if scenario=='iid':target=source.copy()
            if scenario=='mild_moment_shift':target=.9*target+.1*target[::-1]
            if scenario=='label_flip':target=target[::-1].copy()
            train=sample(source,NS,rng); cal=sample(source,NS,rng); test=sample(target,NT,rng)
            w=test.sum(0).ravel()/NT; q=test[1].ravel()/NT
            b=((train[1]+1)/(train.sum(0)+2)).ravel()
            c=train+1; prior=c.sum((1,2))/c.sum(); nb=np.stack([prior[k]*np.outer(c[k].sum(1)/c[k].sum(),c[k].sum(0)/c[k].sum()) for k in (0,1)]); nb=(nb[1]/nb.sum(0)).ravel()
            A,L,U,eps=matrices(w,cal); A1,L1,U1,_=matrices(w,cal,'one'); p,cert,status=repair(w,b,A,L,U)
            if cert<1e-8:p=b.copy();cert=0.
            one,cert1,s1=repair(w,b,A1,L1,U1)
            if cert1<1e-8:one=b.copy();cert1=0.
            center,_,sc=repair(w,b,A,L,U,np.full_like(b,.5))
            methods={'source':(b,0.,'ok'),'naive_bayes':(nb,0.,'ok'),'one_view':(one,cert1,s1),'max_entropy_brier':(center,0.,sc),'GCMR':(p,cert,status)}
            base=float(w@(b*b)+q@(1-2*b)); feasible=bool(np.all(A@q>=L-1e-8) and np.all(A@q<=U+1e-8))
            for name,(pred,certificate,st) in methods.items():
                risk=float(w@(pred*pred)+q@(1-2*pred)); out.append(dict(scenario=scenario,seed=seed,method=name,brier=risk,gain=base-risk,certificate=certificate,status=st,actual_labels_feasible=feasible,changed=bool(np.max(abs(pred-b))>1e-8),radius=eps))
    df=pd.DataFrame(out);df.to_csv(ROOT/'pilot_results.csv',index=False)
    summary=df.groupby(['scenario','method']).agg(brier=('brier','mean'),gain=('gain','mean'),certificate=('certificate','mean'),changed=('changed','sum'),feasible=('actual_labels_feasible','sum'),failures=('status',lambda s:(s!='ok').sum()),negative=('gain',lambda a:(a< -1e-8).sum())).reset_index()
    summary.to_csv(ROOT/'pilot_summary.csv',index=False);print(summary.to_string(index=False));print('seconds',perf_counter()-start)
    g=df[df.method=='GCMR']; assert np.all(g.loc[g.actual_labels_feasible,'gain']+1e-7>=g.loc[g.actual_labels_feasible,'certificate']); print('certificate verified on all feasible runs')
    (ROOT/'pilot_metadata.json').write_text(json.dumps({'n_train':NS,'n_cal':NS,'n_target':NT,'seeds':list(SEEDS),'delta':DELTA,'runtime_sec':perf_counter()-start,'fit_count':len(df),'numpy':np.__version__},indent=2))
if __name__=='__main__':run()
