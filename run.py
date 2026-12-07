import os,json,datetime,html
from pathlib import Path
import numpy as np
import pandas as pd
from ingest import C,read_daily
from model import fit_predict,calendar,scores
from research import history,analogues,enso_history
from benchmark import get,weekly_seasonal

def save(path,obj):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True); tmp=p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding="utf8"); os.replace(tmp,p)

def archived_metrics(archives,d,loc,issue):
    a=[]
    for p in archives:
        j=json.loads(p.read_text()); old=j["locations"].get(loc,{})
        for row in old.get("forecast",[]):
            date=pd.Timestamp(row["date"])
            if date not in d.index or pd.isna(d.loc[date,"tmax"]): continue
            a.append({**row,"issued":j["issue_date"],"actual":float(d.loc[date,"tmax"])})
    if not a:return {"latest":None,"metrics":[],"pending":True}
    z=pd.DataFrame(a); z["date"]=pd.to_datetime(z.date)
    metrics=[]
    for window in (7,30,90):
        # Windows end at latest verified target, not today (ERA5 latency).
        cutoff=z.date.max()-pd.Timedelta(days=window-1)
        recent=z[z.date>=cutoff]
        for lead,g in recent.groupby("lead"):
            pair=g.dropna(subset=["ecmwf"]) if "ecmwf" in g else g.iloc[:0]
            for name,col,subset in [("V7","v7",g),("V7 matched","v7",pair),("ECMWF IFS","ecmwf",pair)]:
                if subset.empty: continue
                s=scores(subset.actual,subset[col]);s.update(window=window,lead=int(lead),model=name)
                if col=="v7":
                    for t in C["thresholds"]: s[f"brier{t}"]=float(((subset[f"p{t}"]-(subset.actual>=t))**2).mean())
                    s["coverage80"]=float(((subset.actual>=subset.low)&(subset.actual<=subset.high)).mean())
                metrics.append(s)
    latest=z.sort_values(["date","lead"],ascending=[False,True]).iloc[0].dropna().to_dict()
    latest["date"]=str(latest["date"].date())
    return {"latest":latest,"metrics":metrics,"pending":False}

def main():
    now=pd.Timestamp.now(tz="UTC"); issue=now.tz_localize(None).normalize()
    issue_s=str(issue.date()); archives=sorted(Path("state/archive").glob("*.json"))
    x=read_daily()
    if x.empty: raise ValueError("No ERA5 data; bootstrap before issuing forecasts")
    # Do not read data that would not have been available at issue time.
    x=x[x.date<=issue-pd.Timedelta(days=C["era5_lag_days"])]
    output={"issue_date":issue_s,"generated_utc":now.isoformat(),"locations":{},"method":"V7 temperature-only frozen chronological holdout","target_year":C["target_year"],"day_definition":"UTC 00–23 hourly sampled maximum"}
    previous=None
    if archives:
        old=[p for p in archives if p.stem<issue_s]
        if old: previous=json.loads(old[-1].read_text())
    for loc,(lat,lon) in C["locations"].items():
        q=x[x.location==loc].set_index("date").sort_index().loc[str(C["first_year"]):]
        if q.empty: raise ValueError("Missing "+loc)
        d=q.asfreq("D")
        rows,win,rank,ev,norm,last,f=fit_predict(d,issue,C)
        h=history(d,issue,C); status=[]
        if os.getenv("REFRESH_OUTCOME")=="failure": status.append("ERA5 refresh failed; existing stored data used")
        if "source" in q:
            status.append("Latest available ERA5 provider: "+str(q.source.iloc[-1]))
        if C["benchmark_enabled"]:
            try:
                ext=get(lat,lon).set_index("date").value
                for row in rows:
                    v=ext.get(pd.Timestamp(row["date"]))
                    if v is not None and np.isfinite(v):row["ecmwf"]=float(v)
            except Exception as e:status.append("ECMWF IFS unavailable: "+type(e).__name__)
        else:status.append("ECMWF IFS disabled in configuration")
        season=[]
        if C["seasonal_enabled"]:
            try:
                season=weekly_seasonal(get(lat,lon,True))
                for r in season:
                    idx=pd.date_range(r["date"],periods=7)
                    r["normal"]=float(np.mean(norm[calendar(idx)]))
                    r["anomaly"]=r["value"]-r["normal"]
            except Exception as e:status.append("SEAS5 unavailable: "+type(e).__name__)
        else:status.append("SEAS5 disabled in configuration")
        try: enso=enso_history(d,C)
        except Exception: enso=[];status.append("NOAA ONI unavailable")
        recent=[]
        for date,r in d.tail(45).dropna().iterrows():
            n=float(norm[calendar(pd.DatetimeIndex([date]))[0]])
            recent.append({"date":str(date.date()),"tmax":float(r.tmax),"tmin":float(r.tmin),"normal":n,"anomaly":float(r.tmax-n)})
        a=analogues(d,norm,last)
        summary={"peak":max(rows,key=lambda r:r["v7"]) if rows else None}
        for t in (44,45):
            summary[f"peak{t}"]=max(rows,key=lambda r:r[f"p{t}"]) if rows else None
        if previous:
            old=previous["locations"].get(loc,{}).get("forecast",[])
            by={r["date"]:r for r in old}
            for row in rows:
                if row["date"] in by:
                    row["revision"]=row["v7"]-by[row["date"]]["v7"]
                    row["revision44"]=row["p44"]-by[row["date"]]["p44"]
                    row["revision45"]=row["p45"]-by[row["date"]]["p45"]
        changes=[]
        for p in archives[-30:]:
            old=json.loads(p.read_text())
            if old["issue_date"]>=issue_s:continue
            for r in old["locations"].get(loc,{}).get("forecast",[]):
                changes.append({"issued":old["issue_date"],"date":r["date"],"v7":r["v7"],"p44":r["p44"],"p45":r["p45"]})
        if (issue-last).days>C["era5_lag_days"]:status.append("ERA5 sequence is older than configured lag")
        if len(rows)<C["forecast_days"]:status.append("Some horizons unavailable: effective lead limit or insufficient data")
        output["locations"][loc]={"coordinates":[lat,lon],"last_era5":str(last.date()),"lag":(issue-last).days,"model":win,"model_selection":rank,"hindcast":ev,"history":h,"recent":recent,"analogues":a,"enso":enso,"forecast":rows,"seasonal":season,"summary":summary,"verification":archived_metrics(archives,d,loc,issue),"revisions":changes,"status":status}
    # First published issue each day is immutable. Re-running republishes same snapshot.
    archive=Path("state/archive")/(issue_s+".json")
    if archive.exists(): output=json.loads(archive.read_text())
    else: save(archive,output)
    save("docs/latest.json",output)
    lines=["ERA5 Climate Intelligence V7 | "+output["issue_date"],"Research forecasts only; UTC hourly sampled daily maximum.",""]
    for loc,v in output["locations"].items():
        lines += [loc+" — "+v["model"]+" | ERA5 through "+v["last_era5"]+" ("+str(v["lag"])+" days old)"]
        s=v["summary"]; p=s["peak"]
        if p:
            lines += [f"Expected peak {p['v7']:.1f}°C on {p['date']} (80% empirical interval {p['low']:.1f}–{p['high']:.1f}°C)."]
            for t in (44,45):
                r=s[f"peak{t}"];lines += [f"Highest daily probability ≥{t}°C: {r['p'+str(t)]:.0%} on {r['date']} (calibration n={r['calibration_n']})."]
            weeks=[r for r in v["forecast"] if "weekly" in r]
            for t in (44,45):
                if weeks:
                    w=max(weeks,key=lambda r:r["weekly"][f"p{t}"])
                    lines += [f"Highest rolling 7-day chance of ≥{t}°C: {w['weekly'][f'p{t}']:.0%}, {w['date']}–{w['weekly']['end']} (matched historical residual paths; n={w['weekly']['n']})."]
            if "revision" in p:lines += [f"Same-date revision: {p['revision']:+.1f}°C; ≥44°C probability {100*p['revision44']:+.0f} percentage points."]
            if "ecmwf" in p:lines += [f"ECMWF IFS benchmark on that date: {p['ecmwf']:.1f}°C."]
        else:lines += ["No valid forecast for this issue."]
        if v["recent"]:
            r=v["recent"][-1];lines += [f"Latest ERA5 max {r['tmax']:.1f}°C; anomaly {r['anomaly']:+.1f}°C vs training climatology."]
        h=v["history"]
        for t in (44,45):
            f=next(q for q in h["frequency"] if q["threshold"]==t)
            w=max(h["weekly"],key=lambda r:r[f"p{t}"])
            lines += [f"Historical ≥{t}°C: {f['days']:.1f} days/season; peak weekly historical risk {w['p'+str(t)]:.0%}, week of {w['date']} (n={h['n']} seasons; not a 2027 forecast)."]
        ver=v["verification"]["latest"]
        if ver:lines += [f"Latest verified target {ver['date']}: V7 {ver['v7']:.1f}°C versus ERA5 {ver['actual']:.1f}°C, error {ver['v7']-ver['actual']:+.1f}°C."]
        else:lines += ["Live verification pending; historical holdout is not live accuracy."]
        matched=[m for m in v["verification"]["metrics"] if m["window"]==30 and m["lead"]==1 and m["model"] in ("V7","ECMWF IFS","V7 matched")]
        for m in matched:lines += [f"30-day lead-1 {m['model']}: MAE {m['mae']:.2f}°C (n={m['n']})."]
        lines += v["status"]+[""]
    lines += ["Dashboard: "+os.getenv("DASHBOARD_URL","Configure GitHub Pages URL in repository variables."),"Probability is not confidence; rare-event frequencies are empirical estimates, not guarantees. ERA5 is gridded reanalysis, not station observations."]
    Path("docs/bulletin.txt").write_text("\n".join(lines),encoding="utf8")

if __name__=="__main__":main()
