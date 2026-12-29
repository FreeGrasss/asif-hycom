import copernicusmarine as cm, numpy as np, pandas as pd, json, io, urllib.request, time
from PIL import Image
T0=time.time(); H="https://freegrasss.github.io/asif-hycom/"; get=lambda u: urllib.request.urlopen(u,timeout=60).read(); J=json.loads(get(H+"hycom.json"))
S={"n":cm.open_dataset(dataset_id="cmems_sat-si_glo_drift_nrt_north_d",service="arco-geo-series"),"s":cm.open_dataset(dataset_id="cmems_sat-si_glo_drift_nrt_south_d",service="arco-geo-series")}
X=cm.open_dataset(dataset_id="cmems_mod_arc_phy_anfc_nextsim_hm",service="arco-geo-series"); G=cm.open_dataset(dataset_id="cmems_mod_glo_phy_anfc_0.083deg_P1D-m",service="arco-geo-series")
# common grid: 25 km cells round the pole, round Earth
def grid(h,L=3600,D=25):
    g=np.arange(-L+D/2,L,D); x,y=np.meshgrid(g,g); r=np.hypot(x,y); la=np.degrees(np.pi/2-2*np.arctan(r/12742)); lo=np.degrees(np.arctan2(x,-y))-45 if h=="n" else np.degrees(np.arctan2(x,y)); return x,y,la if h=="n" else -la,(lo+180)%360-180
def near(d,la,lo):
    a,b=d.latitude.values,d.longitude.values; return np.round((la-a[0])/(a[1]-a[0])).astype(int).clip(0,len(a)-1),np.round((lo-b[0])/(b[1]-b[0])).astype(int)%len(b)
def turn(h,u,v,lo):
    a=np.radians(lo+45 if h=="n" else lo); c,s=np.cos(a),np.sin(a); return (u*c-v*s,u*s+v*c) if h=="n" else (u*c+v*s,-u*s+v*c)
R={}; K={}
for h in "ns":
    x,y,la,lo=grid(h); ok0=(la>62) if h=="n" else (la<-55); i,j=near(S[h],la,lo); P=[]
    for day in pd.date_range("2026-12-05","2026-12-27",freq="2D"):
        d=S[h].sel(time=day+pd.Timedelta(hours=12),method="nearest"); q={k:d[k].load().values for k in ("dX_mean","dY_mean","dXY_count","dX_stdd","dY_stdd") if k in d}; a={k:v[i,j].astype(float) for k,v in q.items()}
        good=ok0&np.isfinite(a["dX_mean"])
        if good.sum()<200: continue
        M={}
        # HYCOM as the page has it: the map of 12 UTC, mean of two days
        f=J["fields"]["drift" if h=="n" else "S_drift"]; F=J["frames"]["" if h=="n" else "S_"]; k="drift" if h=="n" else "S_drift"
        def hy(dd):
            im=np.asarray(Image.open(io.BytesIO(get(f"{H}{dd:%Y-%m-%d}/{k}.webp"))).convert("RGB")).astype(float); n=len(im); c=((x+F["lim"])/2/F["lim"]*n).astype(int); r=((F["cy"]+F["lim"]-y)/2/F["lim"]*n).astype(int); b=(c<0)|(c>=n)|(r<0)|(r>=n); z=im[r.clip(0,n-1),c.clip(0,n-1)]; z[b]=0; g=z[...,2]>200; v=(z[...,:2]-2)/253*(f["hi"]-f["lo"])+f["lo"]; v[~g]=np.nan; return v
        e=pd.Timestamp(d.time.values); A=e-pd.Timedelta(hours=24)      # to be read against the window that is printed
        for nm,(t0,t1) in {"end":(e-pd.Timedelta(hours=24),e)}.items():
            try:
                D=[t0.normalize(),t1.normalize()] if nm=="end" else [e.normalize()]; v=np.nanmean([hy(dd) for dd in D],0); M["hycom "+nm]=(v[...,0],v[...,1])
            except Exception as ex: print("HY",repr(ex)[:200],flush=True)
            if h=="n":
                ii,jj=near(X,la,lo); us=[]; 
                for t in pd.date_range(t0,t1,freq="2h",inclusive="left"): z=X[["vxsi","vysi"]].sel(time=t+pd.Timedelta(hours=1),method="nearest").load(); us.append((z.vxsi.values[ii,jj],z.vysi.values[ii,jj]))
                u,v=np.mean(us,0)*86.4; M["nextsim raw"]=(u,v)
            ii,jj=near(G,la,lo); D=pd.date_range(t0.normalize(),t1.normalize()) if (t0.hour or nm=="end") else [t0.normalize()]; ws=[]
            for dd in D: ov=(min(t1,dd+pd.Timedelta(days=1))-max(t0,dd))/pd.Timedelta(days=1); ws.append(ov)
            zz=[G[["usi","vsi"]].sel(time=dd).load() for dd,ov in zip(D,ws) if ov>0]; ws=[o for o in ws if o>0]; u=sum(z.usi.values[ii,jj]*o for z,o in zip(zz,ws))/sum(ws)*86.4; v=sum(z.vsi.values[ii,jj]*o for z,o in zip(zz,ws))/sum(ws)*86.4; M["global raw"]=(u,v)
        P.append((str(day.date()),a["dX_mean"][good],a["dY_mean"][good],{"x":(x[good],y[good]),"ll":(lo[good],la[good]),"q":tuple(a[k][good] for k in a)}|{k:(p[good],q[good]) for k,(p,q) in M.items()})); print(h,day.date(),int(good.sum()),round(time.time()-T0),"s",flush=True)
        if time.time()-T0>(1050 if h=="n" else 2100): break
    K[h]=P
import pickle; pickle.dump(K,open("out/k.pkl","wb"))
for n,d,vs in (("S",S["n"],("dX_mean","dY_mean")),("X",X,("vxsi","vysi")),("G",G,("usi","vsi"))):
    print("@",n,{k:v for k,v in d.attrs.items() if k in("title","comment","summary","source")},flush=True)
    for v in vs: print("@",v,dict(d[v].attrs),flush=True)
