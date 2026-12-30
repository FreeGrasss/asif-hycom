import copernicusmarine as cm, numpy as np, pandas as pd, time
seen=set()
for word in ("drift","siu","displacement"):
    try:
        for p in cm.describe(contains=[word],disable_progress_bar=True).products:
            if "SEAICE" not in p.product_id.upper() or p.product_id in seen: continue
            seen.add(p.product_id)
            for d in p.datasets:
                for v in d.versions[:1]:
                    for q in v.parts[:1]:
                        for s in q.services:
                            if s.service_name not in ("arco-geo-series","arco-time-series"): continue
                            tt=[(c.coordinate_id,c.minimum_value,c.maximum_value,c.step) for z in s.variables[:1] for c in z.coordinates]
                            f=lambda c: (str(pd.Timestamp(c[1],unit="ms"))[:16],str(pd.Timestamp(c[2],unit="ms"))[:16]) if c[0]=="time" and c[1] else c[1:]
                            print(p.product_id,"|",d.dataset_id,"|",s.service_name,"|",[z.short_name for z in s.variables][:12],"|",{c[0]:f(c) for c in tt},flush=True)
    except Exception as e: print("describe",word,repr(e)[:300],flush=True)
D=cm.open_dataset(dataset_id="cmems_sat-si_glo_drift_nrt_north_d",service="arco-geo-series"); print(D); print(D.time.values[[0,-1]],len(D.time))
B=D.sel(longitude=slice(-25,25),latitude=slice(76,84)); print(B.sizes); t0=time.time(); z=B[["dX_mean","dY_mean"]].isel(time=slice(-40,None)).load(); print("40 days",time.time()-t0,"s",np.isfinite(z.dX_mean.values).mean((1,2)).round(2))
for v in D.data_vars: print("@",v,dict(D[v].attrs))
