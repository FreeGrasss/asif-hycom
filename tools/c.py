# second look: the height of every month (the monthly files have only the difference from the mean, so the mean itself comes from one day), and the same place every year
import copernicusmarine as cm, numpy as np, pandas as pd, time, traceback
T0=time.time(); B=dict(latitude=slice(62.5,75.5),longitude=slice(-14,22))
def say(*a): print(*a,round(time.time()-T0),"s",flush=True)
def pack(n,d,v,scale):
    d=d.sel(**B)[v].load(); a={k:np.where(np.isfinite(d[k].values),np.round(d[k].values*scale),-32768).astype(np.int16) for k in v}
    np.savez_compressed(f"out/{n}.npz",t=np.atleast_1d(d.time.values).astype("datetime64[h]").astype(str),la=d.latitude.values,lo=d.longitude.values,**a); say("SAVED",n,a[v[0]].shape); return d
M="cmems_obs-sl_glo_phy-ssh_my_allsat-l4-duacs-0.125deg_P1"
try:
    d=cm.open_dataset(dataset_id=M+"M-m"); say(list(d.data_vars),str(d.time.values[0])[:10],str(d.time.values[-1])[:10],d.sizes); pack("months",d,["sla"],10000)
except Exception as e: say("months",traceback.format_exc()[-600:])
try:
    d=cm.open_dataset(dataset_id=M+"D",service="arco-geo-series"); say(str(d.time.values[0])[:10],str(d.time.values[-1])[:10]); pack("mean",d.sel(time=slice("2010-07-01","2010-07-02")),["adt","sla"],10000)
    pack("first",d.sel(time=slice("1993-01-01","1993-01-12")),["adt","ugos","vgos"],1000)
except Exception as e: say("day",traceback.format_exc()[-600:])
