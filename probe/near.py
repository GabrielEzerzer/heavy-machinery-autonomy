"""near.py SRC SOIL PATH PLACE MM : signed errors of today's method and SRC, stage by stage."""
import sys,json; from pathlib import Path; src,soil,path,place,mm=sys.argv[1:]; sys.path.insert(0,src+"/src")
import warp as wp; wp.config.quiet=True
from hma.world import paths
k=json.load(open(Path(__file__).with_name("references.json")))["paths"]
n=f"{path}-{place}-{float(mm)}-256-{soil}"; fine=k["original"][f"{path}-{place}-12.5-1024-{soil}"]
new=paths._measure((path,place,soil,(float(mm)/1000,256),"cpu"))[0]
for q in ("steel_j","peak_n","raised_kg"):
    most=max(abs(r[q]) for r in fine)/4
    for i,f in enumerate(fine):
        e=lambda r:100*(r[q]-f[q])/max(abs(f[q]),most)
        print(f"{q:10}{f['stage']:10} ref {f[q]:10.2f}  today {k['original'][n][i][q]:10.2f} {e(k['original'][n][i]):+6.2f}%  first panels {e(k['panels'][n][i]):+6.2f}%  this {new[i][q]:10.2f} {e(new[i]):+6.2f}%")
