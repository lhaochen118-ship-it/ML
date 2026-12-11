import numpy as np, json, math, time
from scipy.linalg import hadamard
from pathlib import Path
from threadpoolctl import threadpool_limits
P=32; G=8; N=1024; NT=2048; SEEDS=12
I,J=np.triu_indices(P,1); H=hadamard(G).astype(float); L=np.eye(G)*np.sqrt(G)

def gen(rng,n,mode):
    x=rng.choice([-1.,1.],(n,P)); c=np.tile(np.arange(G),n//G); rng.shuffle(c)
    coef=np.zeros((3,G));
    if mode=='shared': coef[:]=np.array([1.,.8,.6])[:,None]
    elif mode=='switch': coef[0]=H[:,1];coef[1]=.8*H[:,3];coef[2]=.6*H[:,5]
    elif mode=='localized': coef[0]=L[:,0];coef[1]=.8*L[:,2];coef[2]=.6*L[:,4]
    elif mode=='mixed': coef[0]=1.;coef[1]=.8*H[:,3];coef[2]=.6*L[:,4]
    # fixed true pairs (0,1),(2,3),(4,5); selection is feature permutation equivariant except ties
    signal=sum(coef[a,c]*x[:,2*a]*x[:,2*a+1] for a in range(3))
    return x,c,signal+rng.normal(size=n),signal

def select(x,c,y,method):
    n=len(y); z=x[:,I]*x[:,J]; m=np.stack([z[c==g].T@y[c==g]/n for g in range(G)],1)
    scores={'walsh':m@H,'local':m@L,'pooled':m.sum(1)[:,None]}
    # Robust estimate of marginal null moment variance, not residual noise variance.
    w=scores['pooled'][:,0]; v=(np.median(np.abs(w-np.median(w)))/.67448975)**2
    families=['walsh','local'] if method=='adaptive' else [method]
    candidates=[]
    for b in families:
        a=scores[b]; q=a.shape[1]; order=np.argsort(-np.abs(a),axis=1); sq=np.take_along_axis(a*a,order,axis=1); cum=np.cumsum(sq,axis=1)
        # Fixed MDL-inspired penalty. No hyperparameter sweep.
        pen=np.array([2*v*(math.log(len(I))+math.log(len(families))+math.log(math.comb(q,k))+k) for k in range(1,q+1)])
        gain=cum-pen; k=np.argmax(gain,axis=1); best=gain[np.arange(len(I)),k]
        candidates.extend((float(best[p]),p,b,order[p,:k[p]+1].tolist()) for p in range(len(I)))
    candidates.sort(reverse=True); seen=set(); out=[]
    for gain,p,b,idx in candidates:
        if gain<=0 or len(seen)>=4: break
        if p in seen: continue
        seen.add(p);out.append((p,b,idx))
    return out

def design(x,c,selected):
    cols=[np.ones(len(x))]; banks={'walsh':H,'local':L,'pooled':np.ones((G,1))}
    for p,b,idx in selected:
        zz=x[:,I[p]]*x[:,J[p]]
        cols.extend(zz*banks[b][c,k] for k in idx)
    return np.column_stack(cols)

def run():
    rows=[]; truth={(0,1),(2,3),(4,5)}
    with threadpool_limits(limits=1):
      for mode in ['shared','switch','localized','mixed','null']:
        for seed in range(SEEDS):
          rng=np.random.default_rng(seed);x,c,y,s=gen(rng,N,mode);xt,ct,yt,st=gen(rng,NT,mode)
          for method in ['pooled','walsh','local','adaptive']:
            t=time.perf_counter();sel=select(x,c,y,method);a=design(x,c,sel);at=design(xt,ct,sel);pen=np.eye(a.shape[1]);pen[0,0]=0;w=np.linalg.solve(a.T@a+pen,a.T@y);pred=at@w
            found={(int(I[p]),int(J[p])) for p,b,k in sel};target=truth if mode!='null' else set()
            rows.append(dict(mode=mode,seed=seed,method=method,excess_mse=float(np.mean((pred-st)**2)),test_mse=float(np.mean((pred-yt)**2)),recall=len(found&target)/3 if target else None,false_pairs=len(found-target),terms=sum(len(k) for p,b,k in sel),seconds=time.perf_counter()-t))
    summary=[]
    for mode in ['shared','switch','localized','mixed','null']:
      for method in ['pooled','walsh','local','adaptive']:
        r=[a for a in rows if a['mode']==mode and a['method']==method]; summary.append(dict(mode=mode,method=method,**{k:float(np.mean([a[k] for a in r])) if r[0][k] is not None else None for k in ['excess_mse','test_mse','recall','false_pairs','terms','seconds']}))
    path=Path(__file__).parent/'pilot_results.json';path.write_text(json.dumps({'config':dict(p=P,g=G,n=N,nt=NT,seeds=SEEDS),'summary':summary,'rows':rows},indent=2));
    for a in summary: print(a['mode'],a['method'],round(a['excess_mse'],4),a['recall'],a['false_pairs'],round(a['terms'],2))
if __name__=='__main__':run()
