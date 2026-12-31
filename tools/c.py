import copernicusmarine as cm, numpy as np, time, os, json
T0=time.time(); ids=[]
c=cm.describe(contains=["carbon"],disable_progress_bar=True); print([p.product_id for p in c.products],flush=True); c.products=[p for p in c.products if "015_008" in p.product_id]
for p in c.products:
    print("@",p.title,"|",(p.description or "")[:1800],flush=True)
    for d in p.datasets:
        ids.append(d.dataset_id); print("-",d.dataset_id,d.dataset_name)
        for v in d.versions[:1]:
            for q in v.parts[:1]:
                for s in q.services[:1]: print("   ",[x.short_name for x in s.variables])
def yearly(ds):
    D=cm.open_dataset(dataset_id=ds,service="arco-time-series"); print("\n##",ds,dict(D.sizes),str(D.time.values[0])[:10],str(D.time.values[-1])[:10],list(D.data_vars),flush=True)
    for v in D.data_vars: print("  @",v,{k:str(x)[:160] for k,x in D[v].attrs.items() if k in("long_name","units","standard_name","comment","valid_min","valid_max")})
    return D
for ds in ids:
    try: D=yearly(ds)
    except Exception as e: print(ds,"no",repr(e)[:300]); continue
    if D.sizes.get("time",0)<200: continue
    V=[v for v in D.data_vars if v.lower() in("ph","omega_ar","fgco2")]
    la,lo=[k for k in D.dims if k.startswith("lat")][0],[k for k in D.dims if k.startswith("lon")][0]; w=np.cos(np.radians(D[la].values))[:,None]; Y=sorted(set(D.time.dt.year.values.tolist())); out,ser={},[]
    SC={"ph":10000,"omega_ar":1000,"fgco2":None}
    for y in Y:
        for go in range(3):
            try: z=D[V].sel(time=str(y)).load(); break
            except Exception as e: print(y,"again",repr(e)[:160],flush=True); time.sleep(15)
        for k in range(z.sizes["time"]):
            row=[str(z.time.values[k])[:10]]
            for v in V:
                a=z[v].values[k]; m=np.isfinite(a); n=m&(D[la].values[:,None]>66.56); row+=[float((a*w)[m].sum()/(m*w).sum()) if m.any() else None, float((a*w)[n].sum()/(n*w).sum()) if n.any() else None]
            ser.append(row)
        for v in V:
            with np.errstate(all="ignore"): a=np.nanmean(z[v].values.astype(np.float64),0)
            f=2 if a.shape[1]>2000 else 1
            if f==2:
                h=a[:a.shape[0]//2*2].reshape(a.shape[0]//2,2,a.shape[1]//2,2); a=np.nanmean(h,(1,3))
            sc=SC[v.lower()]; out.setdefault(v,[]).append(np.where(np.isfinite(a),np.round(a*sc),-32768).astype(np.int16) if sc else a.astype(np.float32))
        print(y,z.sizes["time"],[round(float(ser[-1][1+2*i]),4) for i in range(len(V))],round(time.time()-T0),"s",flush=True)
        json.dump({"vars":V,"rows":ser},open(f"out/{ds[:60]}.json","w"))
    for v,o in out.items():
        q=f"out/{ds[:50]}_{v}.npz"; np.savez_compressed(q,years=np.array(Y),lat=D[la].values,lon=D[lo].values,scale=SC[v.lower()] or 1,v=np.array(o)); print(q,os.path.getsize(q)/1e6,"MB",flush=True)
        if os.path.getsize(q)>90e6: os.remove(q); print("too large, left out")
