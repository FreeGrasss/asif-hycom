import copernicusmarine as cm, numpy as np, pandas as pd, json, io, urllib.request, time
from PIL import Image
T0=time.time(); H="https://freegrasss.github.io/asif-hycom/"; get=lambda u: urllib.request.urlopen(u,timeout=60).read(); J=json.loads(get(H+"hycom.json"))
S={"n":cm.open_dataset(dataset_id="cmems_sat-si_glo_drift_nrt_north_d"),"s":cm.open_dataset(dataset_id="cmems_sat-si_glo_drift_nrt_south_d")}
X=cm.open_dataset(dataset_id="cmems_mod_arc_phy_anfc_nextsim_hm"); G=cm.open_dataset(dataset_id="cmems_mod_glo_phy_anfc_0.083deg_P1D-m")
# common grid: 25 km cells round the pole, round Earth
def grid(h,L=3600,D=25):
    g=np.arange(-L+D/2,L,D); x,y=np.meshgrid(g,g); r=np.hypot(x,y); la=np.degrees(np.pi/2-2*np.arctan(r/12742)); lo=np.degrees(np.arctan2(x,-y))-45 if h=="n" else np.degrees(np.arctan2(x,y)); return x,y,la if h=="n" else -la,(lo+180)%360-180
def near(d,la,lo):
    a,b=d.latitude.values,d.longitude.values; return np.round((la-a[0])/(a[1]-a[0])).astype(int).clip(0,len(a)-1),np.round((lo-b[0])/(b[1]-b[0])).astype(int)%len(b)
def turn(h,u,v,lo):
    a=np.radians(lo+45 if h=="n" else lo); c,s=np.cos(a),np.sin(a); return (u*c-v*s,u*s+v*c) if h=="n" else (u*c+v*s,-u*s+v*c)
R={}
for h in "ns":
    x,y,la,lo=grid(h); ok0=(la>62) if h=="n" else (la<-55); i,j=near(S[h],la,lo); P=[]
    for day in pd.date_range("2026-12-06","2026-12-27"):
        d=S[h].sel(time=day+pd.Timedelta(hours=12),method="nearest"); q={k:d[k].load().values for k in ("dX_mean","dY_mean","dXY_count","time_first","time_last")}; a={k:v[i,j].astype(float) for k,v in q.items()}
        good=ok0&np.isfinite(a["dX_mean"])&(a["dXY_count"]>3)
        try: w=[str(d[k].values)[:16] for k in ("time_period_start","time_period_end")]
        except Exception as e: w=repr(e)[:50]
        if day.day in (6,20): print(h,day.date(),"stamp",d.time.values,"window",w,"first/last",np.nanmedian(a["time_first"][good]) if good.any() else None,np.nanmedian(a["time_last"][good]) if good.any() else None,"flag",d.status_flag.values,"n",good.sum(),"qos",d.qos_stddev_dX.values,flush=True)
        if good.sum()<200: continue
        M={}
        # HYCOM as the page has it: the map of 12 UTC, mean of two days
        f=J["fields"]["drift" if h=="n" else "S_drift"]; F=J["frames"]["" if h=="n" else "S_"]; k="drift" if h=="n" else "S_drift"
        def hy(dd):
            im=np.asarray(Image.open(io.BytesIO(get(f"{H}{dd:%Y-%m-%d}/{k}.webp"))).convert("RGB")).astype(float); n=len(im); c=((x+F["lim"])/2/F["lim"]*n).astype(int); r=((F["cy"]+F["lim"]-y)/2/F["lim"]*n).astype(int); b=(c<0)|(c>=n)|(r<0)|(r>=n); z=im[r.clip(0,n-1),c.clip(0,n-1)]; z[b]=0; g=z[...,2]>200; v=(z[...,:2]-2)/253*(f["hi"]-f["lo"])+f["lo"]; v[~g]=np.nan; return v
        e=pd.Timestamp(d.time.values); A=e-pd.Timedelta(hours=24)      # to be read against the window that is printed
        for nm,(t0,t1) in {"end":(e-pd.Timedelta(hours=24),e),"mid":(e-pd.Timedelta(hours=12),e+pd.Timedelta(hours=12))}.items():
            try:
                D=[t0.normalize(),t1.normalize()] if nm=="end" else [e.normalize()]; v=np.nanmean([hy(dd) for dd in D],0); M["hycom "+nm]=(v[...,0],v[...,1])
            except Exception as ex: pass
            if h=="n":
                ii,jj=near(X,la,lo); us=[]; 
                for t in pd.date_range(t0,t1,freq="4h",inclusive="left"): z=X[["vxsi","vysi"]].sel(time=t+pd.Timedelta(hours=2),method="nearest").load(); us.append((z.vxsi.values[ii,jj],z.vysi.values[ii,jj]))
                u,v=np.mean(us,0)*86.4; M["nextsim "+nm]=turn(h,u,v,lo)
            ii,jj=near(G,la,lo); D=pd.date_range(t0.normalize(),t1.normalize()) if (t0.hour or nm=="end") else [t0.normalize()]; ws=[]
            for dd in D: ov=(min(t1,dd+pd.Timedelta(days=1))-max(t0,dd))/pd.Timedelta(days=1); ws.append(ov)
            zz=[G[["usi","vsi"]].sel(time=dd).load() for dd,ov in zip(D,ws) if ov>0]; ws=[o for o in ws if o>0]; u=sum(z.usi.values[ii,jj]*o for z,o in zip(zz,ws))/sum(ws)*86.4; v=sum(z.vsi.values[ii,jj]*o for z,o in zip(zz,ws))/sum(ws)*86.4; M["global "+nm]=turn(h,u,v,lo)
        P.append((str(day.date()),a["dX_mean"][good],a["dY_mean"][good],{k:(p[good],q[good]) for k,(p,q) in M.items()})); print(h,day.date(),int(good.sum()),round(time.time()-T0),"s",flush=True)
        if time.time()-T0>(1500 if h=="n" else 2700): break
    names=sorted({k for p in P for k in p[3]}); all9=[p for p in P if set(names)<=set(p[3])]
    print("#####",h,len(all9),"days")
    sx=np.concatenate([p[1] for p in all9]); sy=np.concatenate([p[2] for p in all9]); V={k:(np.concatenate([p[3][k][0] for p in all9]),np.concatenate([p[3][k][1] for p in all9])) for k in names}; ok=np.all([np.isfinite(v[0])&np.isfinite(v[1]) for v in V.values()],0)&np.isfinite(sx+sy)&(np.hypot(sx,sy)<120); sx,sy=sx[ok],sy[ok]; print("cells",ok.sum(),"measured mean speed",np.hypot(sx,sy).mean(),"rms",np.sqrt((sx**2+sy**2).mean()))
    for k in names:
        u,v=V[k][0][ok],V[k][1][ok]; dot=(u*sx+v*sy).sum(); fac=dot/(u*u+v*v).sum(); cor=dot/np.sqrt((u*u+v*v).sum()*(sx**2+sy**2).sum()); rm=lambda f: np.sqrt(((f*u-sx)**2+(f*v-sy)**2).mean()); flip=(u*sx-v*sy).sum()/np.sqrt((u*u+v*v).sum()*(sx**2+sy**2).sum())
        print(f"{k:14s} speed {np.hypot(u,v).mean():.2f} corr {cor:.3f} (flip y {flip:.3f}) best factor {fac:.2f} rmse best {rm(fac):.2f} at 1: {rm(1):.2f} at .7: {rm(.7):.2f}")
