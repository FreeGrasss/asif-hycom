import copernicusmarine as cm, numpy as np, time
def T(n,f):
    t=time.time()
    try: r=f(); print(n,round(time.time()-t,1),"s",getattr(r,"shape",""),flush=True)
    except Exception as e: print(n,"FAIL",repr(e)[:200],flush=True)
for sv in ("arco-geo-series","arco-time-series"):
    X=cm.open_dataset(dataset_id="cmems_mod_arc_phy_anfc_nextsim_hm",service=sv); print(sv,X.vxsi.encoding.get("chunks"),X.vxsi.encoding.get("preferred_chunks"),flush=True)
    T("1 hour full",lambda: X.vxsi.sel(time="2026-12-20T03:00",method="nearest").load())
    T("1 hour north of 62",lambda: X.vysi.sel(time="2026-12-20T05:00",method="nearest").sel(latitude=slice(62,90)).load())
    if sv=="arco-geo-series": T("6 hours",lambda: X.vxsi.sel(time=slice("2026-12-21T00:00","2026-12-21T05:59")).load())
for i in ("cmems_sat-si_glo_drift_nrt_north_d","cmems_mod_glo_phy_anfc_0.083deg_P1D-m"):
    d=cm.open_dataset(dataset_id=i,service="arco-geo-series"); v="dX_mean" if "drift" in i else "usi"; print(i,d[v].encoding.get("chunks")); T(i,lambda: d[v].sel(time="2026-12-20",method="nearest").load())
d=cm.open_dataset(dataset_id="cmems_sat-si_glo_drift_nrt_north_d"); q=d.sel(time="2026-12-20T12:00",method="nearest"); print(q.time.values,q.time_period_start.values,q.time_period_end.values,np.nanmedian(q.time_first.load().values),np.nanmedian(q.time_last.load().values),q.status_flag.values,q.qos_stddev_dX.values,q.time_first.attrs)
