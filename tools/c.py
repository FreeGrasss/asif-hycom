import copernicusmarine as cm, numpy as np
for i in ("cmems_sat-si_glo_drift_nrt_north_d","cmems_sat-si_glo_drift_nrt_south_d","DMI-ARC-SEAICE_BERG_MOSAIC-L4-NRT-OBS","DMI-ARC-SEAICE_BERG_MOSAIC_IW-L4-NRT-OBS","cmems_obs-si_arc_phy_berg-mos-rcmln_nrt_l3-10km_P1D_irr","cmems_mod_glo_phy_anfc_0.083deg_P1D-m","esa_obs-si_ant_phy-sit_nrt_l4-multi_P1D-m"):
    try:
        d=cm.open_dataset(dataset_id=i); print("==",i,dict(d.sizes)); print({k:str(v)[:300] for k,v in d.attrs.items()})
        for c in d.coords: v=d[c].values; print("  coord",c,v.shape,v.ravel()[:2],v.ravel()[-3:],d[c].attrs)
        for v in d.data_vars: print("  ",v,d[v].dims,{k:str(q)[:160] for k,q in d[v].attrs.items()})
    except Exception as e: print("FAIL",i,repr(e)[:300])
for i in ("cmems_sat-si_arc_berg-point_nrt_ew_d","cmems_sat-si_arc_berg-point_nrt_iw_d","cmems_obs-si_arc_phy_berg-point-mos-rcmln_nrt_l3_P1D_irr"):
    try:
        import subprocess
        r=cm.get(dataset_id=i,filter="*2026/12/*",dry_run=True); f=[str(q.filename)+" "+str(q.file_size)+" "+str(q.s3_url)[-120:] for q in r.files]; print("==",i,len(f)); print("\n".join(f[-6:]))
        r=cm.get(dataset_id=i,filter="*"+r.files[-1].filename,output_directory="/tmp/b"); import xarray as xr; p=r.files[-1].file_path; print(p)
        try: print(xr.open_dataset(p))
        except Exception as e: print(repr(e)[:200]); print(open(p,"rb").read()[:1500])
    except Exception as e: print("FAIL",i,repr(e)[:400])
