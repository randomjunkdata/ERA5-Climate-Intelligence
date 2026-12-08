"""Daily V8 forecast, immutable archive, daily verification and plain-language bulletin."""
import os, json
from pathlib import Path
import numpy as np
import pandas as pd
from ingest import C, read_daily
from temperature_v8 import fit, normals, normal_at, score, VARS, H
from benchmark import get, weekly_seasonal
from research import history, enso_history
from climate_metrics import normal_table, normal_at as standard_at, classify, EVENTS

ARCHIVE=Path("state/archive/v8")
DASH=Path("docs")

def save(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,allow_nan=False,indent=2),encoding="utf8")
    os.replace(tmp,p)

def verified(archives,loc,d,issue):
    rows=[]
    for a in archives:
        if pd.Timestamp(a["issue_date"])>=issue: continue
        for r in a["locations"].get(loc,{}).get("forecast",[]):
            day=pd.Timestamp(r["date"])
            if day in d.index and d.loc[day,VARS].notna().all():
                rows.append(dict(r,issued=a["issue_date"],actual={v:float(d.loc[day,v]) for v in VARS}))
    return rows

def adaptive_weights(rows,weights,week,var):
    j=VARS.index(var); z=[r for r in rows if (r["lead"]-1)//7+1==week]
    if not z: return {k:w[j] for k,w in weights.items()},0,0.
    latest=max(r["date"] for r in z)
    z=[r for r in z if pd.Timestamp(r["date"])>=pd.Timestamp(latest)-pd.Timedelta(days=89)]
    # Use only matched rows for every current model. Shrink toward historical validation.
    z=[r for r in z if all(k in r["models"] for k in weights)]
    n=len(set(r["date"] for r in z))
    w={k:x[j] for k,x in weights.items()}
    if n<15: return w,n,0.
    err={k:np.mean([abs(r["models"][k][var]-r["actual"][var]) for r in z]) for k in w}
    learned={k:1/max(v,.1)**3 for k,v in err.items()}
    s=sum(learned.values()); alpha=min(.7,n/(n+40))
    w={k:(1-alpha)*w[k]+alpha*learned[k]/s for k in w}
    bias=np.mean([r["actual"][var]-sum(w[k]*r["models"][k][var] for k in w) for r in z])
    return w,n,float(np.clip(alpha*bias,-3,3))

def live_metrics(rows):
    out=[]
    if not rows: return out,[]
    latest=max(r["date"] for r in rows)
    recent=[r for r in rows if pd.Timestamp(r["date"])>=pd.Timestamp(latest)-pd.Timedelta(days=89)]
    for v in VARS:
        for week in range(1,4):
            z=[r for r in recent if (r["lead"]-1)//7+1==week]
            if not z: continue
            for model in ("base","adjusted","ecmwf"):
                q=[r for r in z if r.get(model,{}).get(v) is not None]
                if not q: continue
                s=score([r["actual"][v] for r in q],[r[model][v] for r in q])
                if model=="adjusted":
                    qint=[r for r in q if v in r["low"] and v in r["high"]]
                    if qint: s["coverage80"]=float(np.mean([r["low"][v]<=r["actual"][v]<=r["high"][v] for r in qint]))
                    if v=="tmax":
                        for t in (44,45):
                            qp=[r for r in q if r.get("p"+str(t)) is not None]
                            if qp: s["brier"+str(t)]=float(np.mean([(r["p"+str(t)]-float(r["actual"][v]>=t))**2 for r in qp]))
                out.append(dict(var=v,week=week,model=model,dates=len(set(r["date"] for r in q)),**s))
            # Identical targets for external benchmark comparison.
            q=[r for r in z if r.get("ecmwf",{}).get(v) is not None]
            if q:
                s=score([r["actual"][v] for r in q],[r["adjusted"][v] for r in q])
                out.append(dict(var=v,week=week,model="adjusted_matched",dates=len(set(r["date"] for r in q)),**s))
    trend=[]
    for day in sorted(set(r["date"] for r in recent)):
        z=[r for r in recent if r["date"]==day]
        t={"date":day,"pairs":len(z)}
        for v in VARS:
            for m in ("base","adjusted"):
                t[v+"_"+m]=float(np.mean([abs(r[m][v]-r["actual"][v]) for r in z]))
        trend.append(t)
    return out,trend

def location(d,loc,coords,issue,archives,optional=True):
    f=fit(d,issue,int(C["era5_lag_days"]),optional)
    rows=verified(archives,loc,d,issue)
    reference=normal_table(d)
    adjustments={}
    for week in range(1,4):
        adjustments[str(week)]={}
        for v in VARS:
            w,n,b=adaptive_weights(rows,f["weights"],week,v)
            adjustments[str(week)][v]=dict(weights=w,verified_dates=n,correction=b)
    forecast=[]
    for lead in range(1,22):
        date=issue+pd.Timedelta(days=lead); h=(date-f["last"]).days
        p={k:{v:float(a[h-1,j]) for j,v in enumerate(VARS)} for k,a in f["base"].items()}
        w=adjustments[str((lead-1)//7+1)]
        r=dict(date=str(date.date()),lead=lead,effective_lead=h,models=p,normal={},base={},adjusted={},low={},high={},p44=None,p45=None,calibration_n={},ecmwf={})
        for j,v in enumerate(VARS):
            r["normal"][v]=float(standard_at(reference,[date])[0,j])
            r["base"][v]=float(sum(f["weights"][k][j]*p[k][v] for k in p))
            r["adjusted"][v]=float(sum(w[v]["weights"][k]*p[k][v] for k in p)+w[v]["correction"])
        for m in ("base","adjusted"):
            if r[m]["tmin"]>r[m]["tmax"]:
                r[m]["tmin"],r[m]["tmax"]=r[m]["tmax"],r[m]["tmin"]
        for j,v in enumerate(VARS):
            cd=f["cal_dates"]+pd.Timedelta(days=h)
            delta=np.abs(cd.dayofyear.to_numpy()-date.dayofyear)
            e=f["residual"][np.minimum(delta,366-delta)<=45,h-1,j]
            e=e[np.isfinite(e)]
            if len(e)<40: e=f["residual"][:,h-1,j]; e=e[np.isfinite(e)]
            r["calibration_n"][v]=int(len(e))
            # Historical residual bands are approximate for adjusted forecasts, not guaranteed coverage.
            if len(e):
                r["low"][v]=float(r["adjusted"][v]+np.quantile(e,.1))
                r["high"][v]=float(r["adjusted"][v]+np.quantile(e,.9))
                if v=="tmax":
                    for t in (44,45):
                        r["p"+str(t)]=float(np.mean(r["adjusted"][v]+e>=t))
        # Joint residuals preserve Tmax/Tmin dependence for indicative IMD event probabilities.
        cd=f["cal_dates"]+pd.Timedelta(days=h)
        delta=np.abs(cd.dayofyear.to_numpy()-date.dayofyear)
        er=f["residual"][np.minimum(delta,366-delta)<=45,h-1,:]
        er=er[np.isfinite(er).all(1)]
        if len(er)<40:
            er=f["residual"][:,h-1,:]; er=er[np.isfinite(er).all(1)]
        r["event_probability"]={}
        if len(er):
            simulated=np.array([r["adjusted"][v] for v in VARS])+er
            cl=classify(simulated,np.array([r["normal"][v] for v in VARS]))
            r["event_probability"]={e:float(np.mean(cl[e]>0)) for e in EVENTS}
            r["p44"]=r["event_probability"]["44"]; r["p45"]=r["event_probability"]["45"]
        forecast.append(r)
    statuses=[]
    if os.getenv("REFRESH_OUTCOME")=="failure": statuses.append("Refresh reported a failure. Forecast uses the stored ERA5 data shown above.")
    if f["lag"]>C["era5_lag_days"]: statuses.append("ERA5 is older than the configured availability lag.")
    if f["errors"]: statuses.append("Unavailable model candidates: "+", ".join(f["errors"]))
    ecmwf_today={}
    if C.get("benchmark_enabled",False):
        try:
            ext=get(*coords).set_index("date")
            if issue in ext.index:
                for var,col in (("tmax","value"),("tmin","minimum")):
                    val=ext.loc[issue,col] if col in ext else None
                    if val is not None and np.isfinite(val):ecmwf_today[var]=float(val)
            for r in forecast:
                day=pd.Timestamp(r["date"])
                if day in ext.index:
                    for var,col in (("tmax","value"),("tmin","minimum")):
                        value=ext.loc[day,col] if col in ext else None
                        if value is not None and np.isfinite(value):r["ecmwf"][var]=float(value)
        except Exception as e: statuses.append("ECMWF comparison unavailable: "+type(e).__name__)
    seasonal=[]; enso=[]
    if C.get("seasonal_enabled",False):
        try:
            seasonal=weekly_seasonal(get(*coords,True))
            for r in seasonal:
                r["normal"]=float(standard_at(reference,pd.date_range(r["date"],periods=7))[:,0].mean())
        except Exception as e: statuses.append("Seasonal outlook unavailable: "+type(e).__name__)
        try: enso=enso_history(d,C)
        except Exception as e: statuses.append("ENSO historical context unavailable: "+type(e).__name__)
    recent=[]
    for day,r in d[VARS].tail(30).dropna().iterrows():
        recent.append(dict(date=str(day.date()),actual={v:float(r[v]) for v in VARS},
            normal=dict(zip(VARS,standard_at(reference,[day])[0].tolist()))))
    h=history(d,issue,dict(C,target_year=issue.year+1))
    metrics,trend=live_metrics(rows)
    prev=next((a["locations"][loc]["forecast"] for a in reversed(archives) if loc in a["locations"]),[])
    prev={r["date"]:r for r in prev}
    for r in forecast:
        if r["date"] in prev:
            r["revision"]={v:r["adjusted"][v]-prev[r["date"]]["adjusted"][v] for v in VARS}
    latest_record=None
    if rows:
        q=sorted(rows,key=lambda r:(r["date"],-r["lead"]))[-1]
        latest_record={k:q[k] for k in ("date","issued","lead","base","adjusted","actual")}
    return dict(latest_record=latest_record,last_era5=str(f["last"].date()),lag=f["lag"],forecast=forecast,recent=recent,
        history=h,seasonal=seasonal,enso=enso,ecmwf_today=ecmwf_today,verification=metrics,trend=trend,adjustments=adjustments,
        hindcast=f["evaluation"],event_hindcast=f["event_eval"],models=list(f["base"]),training_cutoffs=f["training_cutoffs"],status=statuses,latest_verified=max((r["date"] for r in rows),default=None))

def summary(loc,v):
    f=v["forecast"]; maxr=max(f,key=lambda r:r["adjusted"]["tmax"])
    minr=min(f,key=lambda r:r["adjusted"]["tmin"])
    delta={x:np.mean([r["adjusted"][x]-r["normal"][x] for r in f]) for x in VARS}
    lines=[f"{loc}: ERA5 through {v['last_era5']} ({v['lag']} days behind issue).",
        f"Highest forecast daytime temperature {maxr['adjusted']['tmax']:.1f}°C on {maxr['date']}; lowest daily minimum {minr['adjusted']['tmin']:.1f}°C on {minr['date']}.",
        f"Three-week average departures from normal: maximum {delta['tmax']:+.1f}°C, minimum {delta['tmin']:+.1f}°C."]
    for t in (44,45):
        q=[r for r in f if r["p"+str(t)] is not None]
        if q:
            r=max(q,key=lambda r:r["p"+str(t)]); lines.append(f"Highest estimated daily chance of ≥{t}°C: {r['p'+str(t)]:.1%} on {r['date']} (historical residual estimate; 0% means no crossing in the sample, not impossible).")
    if v["latest_verified"]:
        lines.append("Latest verified forecast target: "+v["latest_verified"]+".")
        for var in VARS:
            z=[r for r in v["verification"] if r["var"]==var and r["week"]==1]
            a=next((r for r in z if r["model"]=="adjusted"),None); b=next((r for r in z if r["model"]=="base"),None)
            if a and b: lines.append(f"Week 1 {var}: fixed MAE {b['mae']:.2f}°C, adjusted MAE {a['mae']:.2f}°C, {a['n']} matched pairs across {a['dates']} dates.")
    else: lines.append("Live verification pending. Historical backtests are not live accuracy.")
    if max(a["verified_dates"] for w in v["adjustments"].values() for a in w.values())<15:
        lines.append("Daily learning is collecting evidence; correction starts after 15 matched dates per horizon group.")
    return lines+v["status"]

def main():
    now=pd.Timestamp.now(tz="UTC")
    issue=now.tz_localize(None).normalize()
    day=str(issue.date()); path=ARCHIVE/(day+".json")
    if path.exists():
        output=json.loads(path.read_text())
    else:
        x=read_daily()
        if x.empty: raise ValueError("No ERA5 data. Keep existing data/era5_daily.csv or bootstrap.")
        x=x[x.date<=issue-pd.Timedelta(days=C["era5_lag_days"])]
        archives=[json.loads(p.read_text()) for p in sorted(ARCHIVE.glob("*.json"))[-150:] if p.stem<day]
        output=dict(issue_date=day,generated_utc=now.isoformat(),version=8,locations={})
        for loc,coords in C["locations"].items():
            d=x[x.location==loc].set_index("date").sort_index().loc[str(C["first_year"]):].asfreq("D")
            output["locations"][loc]=location(d,loc,coords,issue,archives)
        save(path,output)
    save(DASH/"latest.json",output)
    from dashboard_export import publish
    publish(output,read_daily(),ARCHIVE,DASH,C)
if __name__=="__main__": main()
