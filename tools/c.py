import copernicusmarine as cm, numpy as np, time, signal
class TO(Exception): pass
def al(*a): raise TO()
signal.signal(signal.SIGALRM,al)
def T(n,f,s=240):
    t=time.time(); signal.alarm(s)
    try: r=f(); print("@",n,round(time.time()-t,1),"s",str(getattr(r,"shape",r))[:300],flush=True)
    except BaseException as e: print("@",n,"FAIL",round(time.time()-t,1),repr(e)[:200],flush=True)
    signal.alarm(0)
I="cmems_mod_arc_phy_anfc_nextsim_hm"
T("files",lambda:[(q.filename,round(q.file_size/1e0)) for q in cm.get(dataset_id=I,filter="*202612*",dry_run=True).files][-3:])
for sv in ("arco-geo-series",):
    X=cm.open_dataset(dataset_id=I,service=sv); print("@",sv,X.vxsi.shape,X.vxsi.encoding.get("chunks"),X.vxsi.encoding.get("preferred_chunks"),list(X.data_vars),flush=True)
    T("1h thick",lambda:X.sithick.sel(time="2026-12-20T12:00",method="nearest").load())
    T("1h vx",lambda:X.vxsi.sel(time="2026-12-20T03:00",method="nearest").load())
    T("6h vx",lambda:X.vxsi.sel(time=slice("2026-12-21T00:00","2026-12-21T05:59")).load())
i="cmems_sat-si_glo_drift_nrt_north_d"; d=cm.open_dataset(dataset_id=i,service="arco-geo-series"); print("@",d.dX_mean.shape,d.dX_mean.encoding.get("chunks"),flush=True)
T("sar",lambda:d.dX_mean.sel(time="2026-12-20T12:00",method="nearest").load())
def w():
    q=d.sel(time="2026-12-20T12:00",method="nearest"); return [str(q.time.values),{k:str(v.load().values if v.size<3 else np.nanmedian(v.load().values))[:60] for k,v in q.data_vars.items() if "time" in k},d.time_first.attrs if "time_first" in d else ""]
T("window",w)
