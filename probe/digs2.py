"""digs2.py SOIL OLD NEW : what two full digs on 50 mm cells left behind."""
import numpy as np, json, sys
names=sys.argv[1:]; H=[]
for r in names:
    z=np.load(r); s=json.loads(str(z["summary"])) if str(z["summary"]).startswith("{") else str(z["summary"])
    print(r,s); n=z["cells"].max()+1; side=int(np.ceil(np.sqrt(n))); 
    print("  cut kg",round(float(z["cut_kg"].sum()),1),"revision",z["revision"])
    h={}
    h=np.zeros((side*side+4*side,2)); h[z["cells"]]=z["values"]; H.append((h[:,0],h[:,1],side))
(a,ca,s),(b,cb,_)=H; d=b-a
print("lowest ground mm",round(1e3*a.min(),1),round(1e3*b.min(),1),"highest",round(1e3*a.max(),1),round(1e3*b.max(),1))
dug=(a<-.03)|(b<-.03); up=(a>.02)|(b>.02)
for t,m in (("dug",dug),("raised",up)): print(t,"cells",m.sum(),"volume L",round(1e3*.0025*a[m].sum(),1),round(1e3*.0025*b[m].sum(),1),"height difference mm rms",round(1e3*np.sqrt((d[m]**2).mean()),1),"mean",round(1e3*d[m].mean(),2),"95%",round(1e3*np.quantile(abs(d[m]),.95),1))
