"""digrec.py SRC NAME SOIL : a full dig on 50 mm cells, on the processor."""
import sys, os, time
src,name,soil,out=sys.argv[1:]; sys.path.insert(0,src+"/src"); os.environ["HMA_REVISION"]=name
import warp as wp; wp.config.quiet=True
from hma.world.dig import Dig
t=time.time()
d=Dig(device="cpu",dx=0.05,hz=256,material=soil); d.record(out); print(soil,name,round(time.time()-t),"s",flush=True)
