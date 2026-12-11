"""Fixed-design local-linear mechanism probe; not an end-to-end benchmark."""
import numpy as np, json
from pathlib import Path

def probe(seed, noise, scale, tau=.03, d=12, anchors=48, n=32):
    rng=np.random.default_rng(seed); I=np.eye(d); U=I[:,:2]; target=np.zeros((d,d)); sums={k:np.zeros((d,d)) for k in ['raw_split','ridge_split','cross_unaligned','shared_raw','shared_cross','shared_pooled','shared_oracle_debias']}
    for j in range(anchors):
        g=U@rng.normal(size=2); designs=[]; ys=[]; G=[]; b=[]; cov=[]
        for r in range(2):
            X=rng.normal(size=(n,d))*np.r_[np.ones(2),np.full(d-2,scale)]; X-=X.mean(0); y=X@g+rng.normal(0,noise,n); y-=y.mean(); gram=X.T@X/n; inv=np.linalg.inv(gram); G.append(gram); b.append(inv@X.T@y/n); cov.append(noise**2/n*inv); designs.append(X); ys.append(y)
        H=np.linalg.inv(I+tau*(np.linalg.inv(G[0])+np.linalg.inv(G[1]))/2); a,c=[H@v for v in b]; ar,cr=[np.linalg.solve(G[r]+tau*I,G[r]@b[r]) for r in range(2)]; pooled=np.linalg.solve(G[0]+G[1],G[0]@b[0]+G[1]@b[1]); p=H@pooled; Vp=noise**2/n*np.linalg.inv(G[0]+G[1]); t=H@g; target+=np.outer(t,t)
        sums['raw_split']+=(np.outer(b[0],b[0])+np.outer(b[1],b[1]))/2
        sums['ridge_split']+=(np.outer(ar,ar)+np.outer(cr,cr))/2
        sums['cross_unaligned']+=(np.outer(ar,cr)+np.outer(cr,ar))/2
        sums['shared_raw']+=(np.outer(a,a)+np.outer(c,c))/2
        sums['shared_cross']+=(np.outer(a,c)+np.outer(c,a))/2
        sums['shared_pooled']+=np.outer(p,p)
        sums['shared_oracle_debias']+=np.outer(p,p)-H@Vp@H
    target/=anchors; vals,V=np.linalg.eigh(target); T=V[:,-2:]@V[:,-2:].T
    out={}
    for k,M in sums.items():
        M/=anchors; _,V=np.linalg.eigh(M); P=V[:,-2:]@V[:,-2:].T
        out[k]={'subspace_error':float(np.linalg.norm(P-T,'fro')/2),'relative_matrix_error':float(np.linalg.norm(M-target,'fro')/np.linalg.norm(target,'fro'))}
    return out
if __name__=='__main__':
    result={}
    for name,noise,scale in [('noiseless',0,.15),('isotropic',1,1),('anisotropic',1,.15),('high_noise',2,.15)]:
        runs=[probe(s,noise,scale) for s in range(100)]; result[name]={k:{m:{'mean':float(np.mean([r[k][m] for r in runs])),'sd':float(np.std([r[k][m] for r in runs],ddof=1))} for m in runs[0][k]} for k in runs[0]}
    Path(__file__).with_name('pilot_results.json').write_text(json.dumps(result,indent=2)); print(json.dumps({s:{k:round(v['subspace_error']['mean'],4) for k,v in rs.items()} for s,rs in result.items()},indent=2))
