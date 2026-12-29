import copernicusmarine as cm, subprocess, sys, zipfile, glob, os, numpy as np, struct
subprocess.run([sys.executable,"-m","pip","install","-q","pyshp","pyproj"])
import shapefile
P={}
for i in ("cmems_sat-si_arc_berg-point_nrt_ew_d","cmems_sat-si_arc_berg-point_nrt_iw_d","cmems_obs-si_arc_phy_berg-point-mos-rcmln_nrt_l3_P1D_irr"):
    f=sorted(q.filename for q in cm.get(dataset_id=i,filter="*2026/12/*",dry_run=True).files)[-1]; r=cm.get(dataset_id=i,filter="*"+f,output_directory="/tmp/b",disable_progress_bar=True); z=zipfile.ZipFile(r.files[0].file_path); D="/tmp/b/"+i; z.extractall(D); print("##",i,f,[ (n,z.getinfo(n).file_size) for n in z.namelist()])
    for s in glob.glob(D+"/**/*.shp",recursive=True):
        R=shapefile.Reader(s); print(os.path.basename(s),R.shapeTypeName,len(R),[c[:4] for c in R.fields]); print(open(s[:-4]+".prj").read()[:300] if os.path.exists(s[:-4]+".prj") else "no prj"); print([list(R.record(k)) for k in range(min(3,len(R)))], R.shape(0).points[:2])
        if R.shapeTypeName.startswith("POINT") :
            xy=np.array([q.points[0] for q in R.iterShapes()]); rec=np.array([list(map(str,q)) for q in R.iterRecords()]); np.savez_compressed("out/"+i[-24:].replace("/","")+".npz",xy=xy,rec=rec,names=[c[0] for c in R.fields[1:]])
d=cm.open_dataset(dataset_id="DMI-ARC-SEAICE_BERG_MOSAIC-L4-NRT-OBS"); z=d.sel(time="2026-12-28",method="nearest"); v=z.ibc.load().values; print("mosaic",z.time.values,np.isfinite(v).sum(),np.nanmax(v),np.nanpercentile(v,[50,90,99]))
np.savez_compressed("out/ibc.npz",v=v,lat=d.latitude.values,lon=d.longitude.values)
