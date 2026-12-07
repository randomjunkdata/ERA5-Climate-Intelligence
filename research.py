import numpy as np
import pandas as pd
from model import calendar

def longest(a):
    x=np.r_[False,a,False]; ix=np.flatnonzero(x[1:]!=x[:-1])
    return int(max(ix[1::2]-ix[::2],default=0))

def history(d,issue,c):
    y=d[d.index.year>=c["first_year"]]; seasons=[]
    for yr,g in y.groupby(y.index.year):
        idx=pd.date_range(f"{yr}-03-01",f"{yr}-08-31")
        s=g.tmax.reindex(idx)
        if s.notna().all(): seasons.append((int(yr),s))
    if not seasons: raise ValueError("No complete heat seasons")
    temp=np.arange(37,49,.5)
    curves=[{"threshold":float(t),"days":float(np.mean([(s>=t).sum() for _,s in seasons])),"season_probability":float(np.mean([(s>=t).any() for _,s in seasons]))} for t in temp]
    duration=[{"days":n,**{f"p{t}":float(np.mean([longest(s.values>=t)>=n for _,s in seasons])) for t in c["thresholds"]}} for n in range(1,15)]
    annual=[{"year":yr,"peak":float(s.max()),**{f"days{t}":int((s>=t).sum()) for t in c["thresholds"]}} for yr,s in seasons]
    weekly=[]
    for offset in range(0,184,7):
        v=[s.iloc[offset:offset+7] for _,s in seasons]
        date=pd.Timestamp(f'{c["target_year"]}-03-01')+pd.Timedelta(days=offset)
        row={"date":str(date.date()),"n":len(v),"days":len(v[0]),"mean_tmax":float(np.mean([s.mean() for s in v]))}
        for t in c["thresholds"]:
            row[f"p{t}"]=float(np.mean([(s>=t).any() for s in v])); row[f"expected{t}"]=float(np.mean([(s>=t).sum() for s in v]))
            row[f"p3_{t}"]=float(np.mean([(s>=t).sum()>=3 for s in v])); row[f"p5_{t}"]=float(np.mean([(s>=t).sum()>=5 for s in v]))
        weekly.append(row)
    return {"n":len(seasons),"first":seasons[0][0],"last":seasons[-1][0],"frequency":curves,"duration":duration,"annual":annual,"weekly":weekly}

def analogues(d,norm,last):
    an=d.tmax-pd.Series(norm[calendar(d.index)],index=d.index)
    q=an.loc[last-pd.Timedelta(days=13):last].values
    out=[]
    for i in range(13,len(d)-30):
        dt=d.index[i]
        if dt.year>=last.year: continue
        dist=abs(dt.dayofyear-last.dayofyear); dist=min(dist,365-dist)
        if dist>21: continue
        a=an.iloc[i-13:i+1].values; future=d.tmax.iloc[i+1:i+31]
        if np.isfinite(a).all() and future.notna().all() and len(q)==14:
            out.append((float(np.sqrt(np.mean((a-q)**2))),dt,future))
    selected=[]; used=set()
    for err,dt,fu in sorted(out,key=lambda z:z[0]):
        if dt.year in used: continue
        used.add(dt.year); selected.append({"date":str(dt.date()),"distance":err,"peak7":float(fu.iloc[:7].max()),"peak15":float(fu.iloc[:15].max()),"peak30":float(fu.max())})
        if len(selected)==10: break
    return selected

def enso_history(d,c):
    # Descriptive classification by MAM ONI, NOT official five-season event designation.
    import requests, io
    r=requests.get("https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt",timeout=45)
    r.raise_for_status()
    x=pd.read_csv(io.StringIO(r.text),sep=r"\s+")
    phases=x[x.SEAS=="MAM"].set_index("YR").ANOM
    out=[]
    for name in ("Warm","Cold","Neutral"):
        vals=[]
        for yr,v in phases.items():
            if yr<c["first_year"]: continue
            phase="Warm" if v>=.5 else "Cold" if v<=-.5 else "Neutral"
            s=d.tmax.reindex(pd.date_range(f"{yr}-03-01",f"{yr}-08-31"))
            if phase==name and s.notna().all(): vals.append(s)
        if vals:
            out.append({"phase":name,"n":len(vals),**{f"days{t}":float(np.mean([(a>=t).sum() for a in vals])) for t in c["thresholds"]},**{f"p{t}":float(np.mean([(a>=t).any() for a in vals])) for t in c["thresholds"]}})
    return out
