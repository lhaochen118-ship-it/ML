import numpy as np, json
from scipy.optimize import linprog
from pathlib import Path
out=[]
for name,edges in [('tree',[(0,0),(0,1),(1,1),(1,2),(2,2)]),('cycle',[(0,0),(0,1),(1,1),(1,2),(2,2),(2,0)])]:
    A=np.zeros((6,len(edges)))
    for k,(i,j) in enumerate(edges): A[i,k]=A[3+j,k]=1
    w=np.ones(len(edges))/len(edges); q=.5*w; m=A@q
    widths=[]
    for k in range(len(edges)):
        e=np.eye(len(edges))[k]; lo=linprog(e,A_eq=A,b_eq=m,bounds=list(zip(np.zeros(len(w)),w)),method='highs'); hi=linprog(-e,A_eq=A,b_eq=m,bounds=list(zip(np.zeros(len(w)),w)),method='highs'); assert lo.success and hi.success; widths.append(float(-hi.fun-lo.fun))
    out.append(dict(graph=name,edge_count=len(edges),rank=int(np.linalg.matrix_rank(A)),nullity=int(len(edges)-np.linalg.matrix_rank(A)),mass_interval_widths=widths))
assert max(out[0]['mass_interval_widths'])<1e-9 and min(out[1]['mass_interval_widths'])>0
Path(__file__).with_name('graph_results.json').write_text(json.dumps(out,indent=2)); print(out)
