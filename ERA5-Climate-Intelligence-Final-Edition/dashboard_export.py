"""Publish compact derived views from ERA5 and immutable V8 issues."""
from pathlib import Path
import json, os, re
import numpy as np
import pandas as pd
from climate_metrics import normal_table,normal_at,classify,climatology_prob,event_score,segments,cusum_recent,EVENTS,VARS
from research import history

def write(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,allow_nan=False,separators=(",",":"),ensure_ascii=False),encoding="utf8")
    os.replace(tmp,path)
def number(x):
    return round(float(x),3) if pd.notna(x) and np.isfinite(x) else None

def labels(values):
    names={"heat":"heat wave","cold":"cold wave","cold_day":"cold day","warm_night":"warm night"}
    return [("Severe " if values[e]==2 else "")+name for e,name in names.items() if values[e]>0]

def publish(output,x,archive,dash,c):
    root=dash/"explorer"; issue=pd.Timestamp(output["issue_date"])
    cutoff=issue-pd.Timedelta(days=c["era5_lag_days"])
    x=x[x.date<=cutoff]
    archives=[json.loads(p.read_text()) for p in sorted(archive.glob("*.json")) if p.stem<=output["issue_date"]]
    manifest=dict(issue=output["issue_date"],normal="1991–2020",locations={})
    bulletin=["Daily climate bulletin | "+output["issue_date"],"ERA5 daily UTC grid temperatures; reference 1991–2020.",""]
    for name,v in output["locations"].items():
        slug=re.sub(r"[^a-z0-9]+","-",name.lower()).strip("-")
        d=x[x.location==name].set_index("date").sort_index().loc[str(c["first_year"]):].asfreq("D")
        n=normal_table(d); p=climatology_prob(d,n)
        q=d[VARS].dropna()
        norms=normal_at(n,q.index); flags=classify(q.values,norms)
        years={}
        for i,(day,r) in enumerate(q.iterrows()):
            y=str(day.year)
            # daily arrays: date, Tmax, Tmin, normal Tmax, normal Tmin, IMD labels
            years.setdefault(y,[]).append([str(day.date()),number(r.tmax),number(r.tmin),number(norms[i,0]),number(norms[i,1]),labels({e:flags[e][i] for e in EVENTS})])
        for y,rows in years.items():write(root/slug/(y+".json"),rows)
        a=pd.DataFrame(q.values-norms,index=q.index,columns=VARS)
        monthly=[]
        for (y,m),g in q.groupby([q.index.year,q.index.month]):
            expected=pd.Period(f"{y}-{m:02d}").days_in_month
            monthly.append(dict(year=int(y),month=int(m),n=len(g),expected=expected,tmax=number(g.tmax.mean()),tmin=number(g.tmin.mean()),amax=number(a.loc[g.index,"tmax"].mean()),amin=number(a.loc[g.index,"tmin"].mean())))
        annual=[]
        for y,g in a.groupby(a.index.year):
            expected=366 if pd.Timestamp(y,12,31).is_leap_year else 365
            if len(g)==expected:annual.append(dict(year=int(y),tmax=number(g.tmax.mean()),tmin=number(g.tmin.mean())))
        cp={}
        # Use contiguous complete years only, no artificial gap bridging.
        for var in VARS:
            groups=[]
            for r in annual:
                if not groups or groups[-1][-1]["year"]+1!=r["year"]:groups.append([])
                groups[-1].append(r)
            cp[var]=[dict(start=g[i]["year"],end=g[j-1]["year"],mean=number(mu)) for g in groups for i,j,mu in segments([r[var] for r in g])]
        alarms=cusum_recent(d,n)
        h=history(d,issue,dict(c,target_year=issue.year+1))
        forecast=[]
        for r0 in v["forecast"]:
            r=dict(r0); day=pd.Timestamp(r["date"])
            normal=normal_at(n,[day])[0]; r["normal"]=dict(zip(VARS,map(number,normal)))
            r["classifications"]=labels(classify(np.array([r["adjusted"][var] for var in VARS]),normal))
            forecast.append(r)
        # Existing original issue data are never mutated. Archive viewer loads one issue month.
        bymonth={}; matched=[]
        for old in archives:
            f=old["locations"].get(name,{}).get("forecast",[])
            for r in f:
                day=pd.Timestamp(r["date"])
                if day<=pd.Timestamp(old["issue_date"]):continue
                original=dict(issued=old["issue_date"],date=r["date"],lead=r["lead"],base=r["base"],adjusted=r["adjusted"],ecmwf=r.get("ecmwf",{}),models=r.get("models",{}),low=r.get("low",{}),high=r.get("high",{}),p44=r.get("p44"),p45=r.get("p45"),event_probability=r.get("event_probability",{}))
                if day in q.index:
                    original["actual"]={var:number(q.loc[day,var]) for var in VARS}
                    if pd.Timestamp(old["issue_date"])<issue:matched.append(original)
                bymonth.setdefault(old["issue_date"][:7],[]).append(original)
        for m,rows in bymonth.items():write(root/slug/("issues-"+m+".json"),rows)
        # Compare same forecast-target pairs, latest 90 verified target days.
        if matched:
            last=max(pd.Timestamp(r["date"]) for r in matched)
            matched=[r for r in matched if pd.Timestamp(r["date"])>=last-pd.Timedelta(days=89)]
        metrics=[]; accuracy=[]; model_live=[]
        for w in range(1,4):
            z=[r for r in matched if (r["lead"]-1)//7+1==w]
            if not z:continue
            dates=pd.DatetimeIndex([r["date"] for r in z]); normal=normal_at(n,dates)
            ca=classify(np.array([[r["actual"][var] for var in VARS] for r in z]),normal)
            cb=classify(np.array([[r["adjusted"][var] for var in VARS] for r in z]),normal)
            idx=pd.to_datetime("2000-"+dates.strftime("%m-%d")).dayofyear.to_numpy()-1
            for e in EVENTS:
                prob=[r.get("event_probability",{}).get(e,r.get("p"+e)) for r in z]
                metrics.append(dict(week=w,event=e,**event_score(ca[e]>0,cb[e]>0,prob,p[e][idx])))
            # Live candidate comparison uses identical matched forecast-target pairs.
            common=[r for r in z if all(k in r["models"] for k in v.get("models",[]))]
            if common:
                for var in VARS:
                    for model in [*v.get("models",[]),"Fixed-weight ensemble","Adaptive ensemble"]:
                        pred=[r["base"][var] if model=="Fixed-weight ensemble" else r["adjusted"][var] if model=="Adaptive ensemble" else r["models"][model][var] for r in common]
                        model_live.append(dict(week=w,var=var,model=model,n=len(common),mae=number(np.mean(np.abs(np.array(pred)-np.array([r["actual"][var] for r in common]))))))
            for dt in sorted(set(r["issued"] for r in z)):
                rs=[r for r in z if r["issued"]==dt]
                for var in VARS:
                    accuracy.append(dict(issue=dt,week=w,var=var,n=len(rs),mae=number(np.mean([abs(r["adjusted"][var]-r["actual"][var]) for r in rs]))))
        # For same-day migrated issues, IMD probability wasn't issued; do not retrofit it.
        # Display normal/labels can be recalculated descriptively, probabilities cannot.
        seasonal=[]
        for r in v.get("seasonal",[]):
            rr=dict(r); rr["normal"]=number(normal_at(n,pd.date_range(rr["date"],periods=7))[:,0].mean());seasonal.append(rr)
        today=q.loc[issue] if issue in q.index else None
        first=forecast[0]; peak=max(forecast,key=lambda r:r["adjusted"]["tmax"])
        latest=str(q.index.max().date())
        recent=years[str(q.index.max().year)][-40:]
        if len(recent)<40 and str(q.index.max().year-1) in years:recent=years[str(q.index.max().year-1)][-(40-len(recent)):]+recent
        out=dict(name=name,latest=latest,model_last=v["last_era5"],lag=v["lag"],forecast=forecast,recent=recent,monthly=monthly,annual=annual,segments=cp,alarms=alarms,heat=h,seasonal=seasonal,enso=v.get("enso",[]),ecmwf_today=v.get("ecmwf_today",{}),
            verification=v.get("verification",[]),trend=v.get("trend",[]),hindcast=v.get("hindcast",[]),event_hindcast=v.get("event_hindcast",[]),event_live=metrics,accuracy=accuracy,model_live=model_live,
            models=v.get("models",[]),adjustments=v.get("adjustments",{}),training_cutoffs=v.get("training_cutoffs",{}),status=v.get("status",[]),
            normal_calendar=[[number(z[0]),number(z[1])] for z in n],archive_months=sorted(bymonth,reverse=True),years=sorted(years,reverse=True))
        write(root/slug/"summary.json",out)
        manifest["locations"][name]=slug
        flags=first["classifications"] or ["No extreme classification"]
        movement=[f"{var} {first['adjusted'][var]-first['normal'][var]:+.1f}°C vs normal" for var in VARS]
        alert=alarms.get("tmax"); change=f"Recent CUSUM signal: {alert['direction']} on {alert['date']}." if alert else "No recent maximum-temperature CUSUM alarm."
        verified_n=len(matched)
        bulletin += [f"{name} | ERA5 through {latest}; today not yet verified."+(f" Independent ECMWF today: max {v['ecmwf_today'].get('tmax',float('nan')):.1f}°C, min {v['ecmwf_today'].get('tmin',float('nan')):.1f}°C." if set(v.get("ecmwf_today",{}))==set(VARS) else ""),
                     f"{first['date']} forecast: max {first['adjusted']['tmax']:.1f}°C, min {first['adjusted']['tmin']:.1f}°C; "+", ".join(movement)+".",
                     f"21-day peak {peak['adjusted']['tmax']:.1f}°C on {peak['date']}. Indicative next-day classification: "+", ".join(flags)+".",
                     change+" "+(f"{verified_n} matched forecast-target pairs in recent live verification." if verified_n else "Live verification pending."),""]
    write(root/"manifest.json",manifest)
    bulletin += ["Research classifications, not official IMD warnings. Forecasts are not insurance payout determinations.",os.getenv("DASHBOARD_URL","https://randomjunkdata.github.io/ERA5-Climate-Intelligence/")]
    (dash/"bulletin.txt").write_text("\n".join(bulletin),encoding="utf8")
