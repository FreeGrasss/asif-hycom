# The whirlpool west of Lofoten (for a story on the globe): what the European data have. Only the box round it
import copernicusmarine as cm, numpy as np, pandas as pd, json, time, traceback
T0=time.time(); B=dict(latitude=slice(62.5,75.5),longitude=slice(-14,22))
def say(*a): print(*a,round(time.time()-T0),"s",flush=True)
try:
    c=cm.describe(contains=["duacs"],disable_progress_bar=True)
    for p in c.products:
        for d in p.datasets:
            if "glo" in d.dataset_id and "l4" in d.dataset_id: say("SET",p.product_id,d.dataset_id)
except Exception as e: say("describe",repr(e)[:300])
def opened(i,**k):
    d=cm.open_dataset(dataset_id=i,**k); say("OPEN",i,list(d.data_vars)[:14],str(d.time.values[0])[:10],str(d.time.values[-1])[:10],{q:(float(d[q][0]),float(d[q][1]-d[q][0]),d.sizes[q]) for q in ("latitude","longitude")}); return d
def pack(n,d,v,scale=1000):
    d=d.sel(**B)[v].load(); a={k:np.where(np.isfinite(d[k].values),np.round(d[k].values*scale),-32768).astype(np.int16) for k in v}
    np.savez_compressed(f"out/{n}.npz",t=d.time.values.astype("datetime64[h]").astype(str),la=d.latitude.values,lo=d.longitude.values,**a); say("SAVED",n,a[v[0]].shape); return d
M="cmems_obs-sl_glo_phy-ssh_my_allsat-l4-duacs-0.125deg_P1"; N="cmems_obs-sl_glo_phy-ssh_nrt_allsat-l4-duacs-0.125deg_P1D"
try:
    d=opened(M+"M-m"); pack("months",d,["adt","sla"],10000)
except Exception as e: say("months",traceback.format_exc()[-400:])
try:
    d=opened(M+"D",service="arco-geo-series"); pack("spring2023",d.sel(time=slice("2023-03-10","2023-05-10")),["adt","ugos","vgos"],1000)
    y=d.sel(time=slice("1993-01-01","1993-12-31",7)); pack("weeks1993",y,["adt"],10000)
except Exception as e: say("days",traceback.format_exc()[-400:])
try:
    n=opened(N,service="arco-geo-series"); end=pd.Timestamp(n.time.values[-1]); pack("year",n.sel(time=slice(end-pd.Timedelta(days=370),end)),["adt","ugos","vgos"],1000)
except Exception as e: say("nrt",traceback.format_exc()[-400:])
try:
    for q,v in (("thetao","thetao"),("so","so"),("cur","uo")):
        i=f"cmems_mod_glo_phy-{q}_anfc_0.083deg_P1D-m"; g=opened(i,service="arco-geo-series"); vs=["uo","vo"] if q=="cur" else [v]
        for t in ("2023-04-01","2026-06-15","2026-12-20"):
            z=g[vs].sel(time=t,method="nearest").sel(latitude=slice(68.4,71.2),longitude=slice(-3,9)).load(); np.savez_compressed(f"out/glo_{q}_{t}.npz",la=z.latitude.values,lo=z.longitude.values,de=z.depth.values,**{k:z[k].values.astype(np.float32) for k in vs}); say("GLO",q,t,z[vs[0]].shape)
except Exception as e: say("model",traceback.format_exc()[-400:])
