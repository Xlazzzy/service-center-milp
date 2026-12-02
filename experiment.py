import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import lil_matrix
from time import perf_counter
H=24
rng=np.random.default_rng(42)
n=12
r=rng.integers(0,5,n); p=rng.integers(1,4,n); d=r+rng.integers(5,12,n)
t=rng.integers(2,6,(n,3)); q=rng.random((n,3))>.25; q[:,0]=True; q[:,1]=True
B=np.array([2,3,1])
print('r,p,d,t,q',r,p,d,t,q,sep='\n',flush=True)
def run(n,m,weights=(.4,.3,.3),base=True):
 R,P,D,T,Q,A=r[:n],p[:n],d[:n],t[:n,:m],q[:n,:m],B[:m]; K=H*sum(P)
 opts=[(i,j,s) for i in range(n) for j in range(m) if Q[i,j] for s in range(max(R[i],A[j]),H-T[i,j]+1)]
 N=len(opts); c=np.zeros(N+2); c[-2:]=[weights[2],-weights[2]]
 rows=[]; lo=[]; hi=[]
 def add(row,l,u):rows.append(row);lo.append(l);hi.append(u)
 for i in range(n):add({k:1 for k,(ii,j,s) in enumerate(opts) if ii==i},1,1)
 for j in range(m):
  for h in range(H):add({k:1 for k,(i,jj,s) in enumerate(opts) if jj==j and s<=h<s+T[i,j]},0,1)
  row={k:T[i,j]/H for k,(i,jj,s) in enumerate(opts) if jj==j}; add(row|{N:-1},-np.inf,-A[j]/H);add(row|{N+1:-1},-A[j]/H,np.inf)
 for k,(i,j,s) in enumerate(opts):
  C=s+T[i,j];c[k]=(weights[0]*P[i]*(C-R[i])+weights[1]*P[i]*max(0,C-D[i]))/K
 mat=lil_matrix((len(rows),N+2))
 for a,row in enumerate(rows):
  for k,v in row.items():mat[a,k]=v
 def metrics(sched):
  C=np.array([s+T[i,j] for i,j,s in sched]); ids=np.array([i for i,j,s in sched]); starts=np.array([s for i,j,s in sched]); load=A.copy()
  for i,j,s in sched:load[j]+=T[i,j]
  return [float(np.mean(starts-R[ids])),float(np.mean(C-R[ids])),int(sum(C>D[ids])),int(np.sum(P[ids]*(C-R[ids]))),int(np.sum(P[ids]*np.maximum(0,C-D[ids]))),float((max(load)-min(load))/H),float(np.mean(load)/H),int(max(C))]
 if base:
  for name in ['FIFO','LOAD']:
   avail=A.copy(); load=A.copy(); sched=[]
   for i in sorted(range(n),key=lambda i:(R[i],i)):
    cand=[j for j in range(m) if Q[i,j] and max(R[i],avail[j])+T[i,j]<=H]
    if not cand: print('infeasible baseline');break
    j=min(cand,key=lambda j:(max(R[i],avail[j]),j) if name=='FIFO' else (load[j],j)); s=max(R[i],avail[j]);sched.append((i,j,s));avail[j]=s+T[i,j];load[j]+=T[i,j]
   if len(sched)==n:print(n,m,name,metrics(sched),flush=True)
 st=perf_counter(); res=milp(c,integrality=np.r_[np.ones(N),0,0],bounds=Bounds(0,1),constraints=LinearConstraint(mat.tocsr(),lo,hi),options={'time_limit':8,'mip_rel_gap':0.0001}); elapsed=perf_counter()-st
 if res.x is not None:print(n,m,weights,'MILP',metrics([o for k,o in enumerate(opts) if res.x[k]>.5]),'status',res.status,'gap',res.mip_gap,'sec',elapsed,flush=True)
 else: print('no solution',res.message,flush=True)
for n,m in [(8,3),(12,3),(12,2)]:run(n,m)
for w in [(.6,.3,.1),(.3,.6,.1),(.2,.2,.6)]:run(12,3,w,False)
