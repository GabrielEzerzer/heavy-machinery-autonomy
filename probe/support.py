"""support.py : how far each way of finding a panel's lowest point misses its true lowest sample, over many tilts, for outer panels."""
import sys, io, contextlib, numpy as np
sys.path.insert(0,"src")
from hma.world.articulation import articulated_model
from hma.world import shell as S
with contextlib.redirect_stdout(io.StringIO()): m=articulated_model(tracks=True, soil_dx=0.025)
def groups(points,areas,size):
    got={}; u=np.unique
    def spy(*a,**k):
        r=u(*a,**k)
        if k.get("return_inverse"): got["w"]=r[1].ravel()
        return r
    np.unique=spy
    try: c,a,s=S._panels(points,areas,size)
    finally: np.unique=u
    return c,a,s,got["w"]
rng=np.random.default_rng(0)
ups=[np.array([np.sin(t)*np.cos(r),np.sin(r),np.cos(t)*np.cos(r)]) for t,r in zip(rng.uniform(-np.pi,np.pi,24),rng.uniform(-.15,.15,24))]
for dx in (.1,.05,.025):
    p,a0=S._samples(m,min(dx/2,.025/3)); c,a,s,w=groups(p,a0,dx/2); n=len(c); d=p-c[w]
    unit=a/np.linalg.norm(a,axis=1)[:,None]; k=np.abs(unit).argmax(axis=1); eye=np.eye(3)
    A=[eye[(k+i)%3] for i in (1,2)]
    e1=A[0]-(A[0]*unit).sum(1)[:,None]*unit; e1/=np.linalg.norm(e1,axis=1)[:,None]; e2=np.cross(unit,e1)
    ext=np.zeros((n,2)); lo=np.full((n,2),np.inf); hi=-lo
    q=np.stack([(e1[w]*d).sum(1),(e2[w]*d).sum(1)],1)
    np.maximum.at(ext,w,abs(q)); np.minimum.at(lo,w,q); np.maximum.at(hi,w,q)
    E={k_:[] for k_ in ("spread now","box same both sides","box exact sides","ellipse of box")}
    for up in ups:
        true=np.full(n,-np.inf); np.maximum.at(true,w,-(d@up))
        u1,u2=e1@up,e2@up
        E["spread now"].append(np.linalg.norm(s@up,axis=1)-true)
        E["box same both sides"].append(abs(u1)*ext[:,0]+abs(u2)*ext[:,1]-true)
        E["box exact sides"].append(-(np.minimum(lo[:,0]*u1,hi[:,0]*u1)+np.minimum(lo[:,1]*u2,hi[:,1]*u2))-true)
        E["ellipse of box"].append(np.hypot(u1*ext[:,0],u2*ext[:,1])-true)
    for name,v in E.items():
        v=1000*np.array(v); print(f"dx {dx*1000:5} {name:20} mean {v.mean():+.2f} abs {abs(v).mean():.2f} 5/95% {np.percentile(v,5):+.2f} {np.percentile(v,95):+.2f} worst {abs(v).max():.1f} mm",flush=True)
