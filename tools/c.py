import copernicusmarine as cm, numpy as np, pandas as pd, time, os
T0=time.time()
def box(ds,t0,t1):
    D=cm.open_dataset(dataset_id=ds,service="arco-time-series"); V=[v for v in ("dX_mean","dY_mean","dXY_count","dX_std") if v in D]
    B=D[V].sel(longitude=slice(-30,30),latitude=slice(77,84),time=slice(t0,t1)); return B.isel(longitude=slice(0,None,5))
jobs=[(str(y),"cmems_obs-si_glo_phy-drift-north_my_l4_P1D-m",f"{y}-01-01",f"{y}-12-31") for y in range(2014,2027)]+[("nrt","cmems_sat-si_glo_drift_nrt_north_d","2026-09-01","2026-12-31")]
for n,ds,a,b in jobs:
    for go in range(3):
        try:
            z=box(ds,a,b).load(); break
        except Exception as e: print(n,"again",repr(e)[:200],flush=True); time.sleep(20)
    q=lambda v,k: np.where(np.isfinite(v),np.round(v*k),-32768).clip(-32768,32767).astype(np.int16)
    np.savez_compressed(f"out/sar_{n}.npz",dx=q(z.dX_mean.values,20),dy=q(z.dY_mean.values,20),n=np.nan_to_num(z.dXY_count.values).clip(0,255).astype(np.uint8) if "dXY_count" in z else 0,lat=z.latitude.values,lon=z.longitude.values,time=z.time.values.astype("datetime64[h]").astype(np.int64))
    print(n,dict(z.sizes),str(z.time.values[0])[:16],str(z.time.values[-1])[:16],"filled %.2f"%np.isfinite(z.dX_mean.values).mean(),round(os.path.getsize(f"out/sar_{n}.npz")/1e6,1),"MB",round(time.time()-T0),"s",flush=True)
D=cm.open_dataset(dataset_id="cmems_obs-si_glo_phy-drift-north_my_l4_P1D-m",service="arco-time-series"); print(dict(D.attrs)); print("@ time",dict(D.time.attrs)); [print("@",v,dict(D[v].attrs)) for v in D.data_vars]
