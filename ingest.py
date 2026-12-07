
"""ERA5-only point extraction. UTC days, hourly sampled daily extremes."""
import argparse, json, os, time
from pathlib import Path
import pandas as pd
import numpy as np

C=json.load(open("config.json"))
FILE=Path("data/era5_daily.csv")
COLS=["location","date","tmax","tmin","tmean"]

def aggregate(t, location):
    t=t.sort_index()
    if t.index.duplicated().any():
        raise ValueError("Duplicate hourly timestamps")
    if (t.index != t.index.floor("h")).any():
        raise ValueError("Expected hourly UTC timestamps")
    t=t.where(t.between(-50,65))
    g=t.resample("D")
    out=pd.DataFrame({"tmax":g.max(),"tmin":g.min(),"tmean":g.mean()})
    out=out[g.count()==24].dropna().reset_index(names="date")
    out["location"]=location
    return out[COLS]

def read_daily():
    if not FILE.exists(): return pd.DataFrame(columns=COLS+["source"])
    x=pd.read_csv(FILE,parse_dates=["date"])
    if not set(COLS).issubset(x): raise ValueError("Invalid ERA5 daily schema")
    if "source" not in x: x["source"]="existing/unknown"
    x=x[COLS+["source"]]
    if x.duplicated(["location","date"]).any(): raise ValueError("Duplicate daily records")
    if not (x.tmax.between(-50,65)&x.tmin.between(-50,65)&x.tmean.between(-50,65)&(x.tmin<=x.tmean)&(x.tmean<=x.tmax)).all(): raise ValueError("Invalid daily temperatures")
    return x

def save_daily(new):
    old=read_daily()
    new=new.copy()
    if "source" not in new: new["source"]="imported/unknown"
    x=(new if old.empty else pd.concat([old,new],ignore_index=True)).drop_duplicates(["location","date"],keep="last").sort_values(["location","date"])
    FILE.parent.mkdir(exist_ok=True)
    tmp=FILE.with_suffix(".tmp")
    x.to_csv(tmp,index=False,date_format="%Y-%m-%d",float_format="%.4f")
    os.replace(tmp,FILE)

def import_raw(root):
    parts=[]
    for source in ("GOOGLE_ARCO","EDH"):
        for f in sorted((Path(root)/"01_Raw_ERA5"/source/"t2m").glob("*.parquet")):
            d=pd.read_parquet(f)
            d["time_utc"]=pd.to_datetime(d.time_utc,utc=True).dt.tz_localize(None)
            unit=d.units.str.lower().str.strip()
            kelvin=unit.isin(["k","kelvin"]); celsius=unit.isin(["c","°c","degc","celsius","degree_celsius"])
            if not (kelvin|celsius).all(): raise ValueError("Unexpected temperature unit")
            for loc,(lat,lon) in C["locations"].items():
                q=d[d.location==loc]
                if not np.allclose(q.grid_latitude,lat) or not np.allclose((q.grid_longitude-lon+180)%360-180,0): raise ValueError("Grid mismatch: "+loc)
            d["c"]=pd.to_numeric(d.value)-273.15*kelvin
            parts.append(d[["location","time_utc","c"]])
    if not parts: raise ValueError("No t2m parquet files found")
    d=pd.concat(parts).drop_duplicates(["location","time_utc"],keep="last")
    save_daily(pd.concat([aggregate(q.set_index("time_utc").c,loc) for loc,q in d.groupby("location")]))

def update(bootstrap=False):
    from cloud import open_source, last_complete_date, extract, retry
    first=pd.Timestamp(f'{C["first_year"]}-01-01')
    today=pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
    cutoff=today-pd.Timedelta(days=C["era5_lag_days"])
    locations=C["locations"]
    x=read_daily()
    if x.empty and not bootstrap:
        raise ValueError("Run bootstrap first")

    # CDS ARCO primary, EDH and Google ARCO as fallbacks.
    enabled=[]
    if os.getenv("CDS_KEY"): enabled.append("CDS_ARCO")
    if os.getenv("EDH_API_KEY"): enabled.append("EDH")
    if os.getenv("ENABLE_GOOGLE_ARCO","true").lower()=="true": enabled.append("GOOGLE_ARCO")
    if not any(p!="GOOGLE_ARCO" for p in enabled) and x.empty:
        raise ValueError("Historical bootstrap needs EDH_API_KEY or CDS_KEY")

    failures=[]
    attempted=[]
    skipped=[]
    expected_full=pd.date_range(first,cutoff)

    # Bound each run so completed years can be committed even on slow EDH.
    deadline=time.monotonic()+90*60

    for name in enabled:
        if attempted:
            current=read_daily()
            complete=all(
                expected_full.difference(
                    pd.DatetimeIndex(current[current.location==loc].date)
                ).empty
                for loc in locations
            )
            if complete:
                skipped.append(name)
                print(name, "skipped: ERA5 coverage complete", flush=True)
                continue

        attempted.append(name)
        ds=None

        try:
            ds=retry(lambda:open_source(name),name+" metadata")
            end=min(cutoff,last_complete_date(ds,name))

            if end<first: continue

            current=read_daily()
            missing=[]

            for loc in locations:
                q=current[current.location==loc]
                expected=pd.date_range(first,end)
                missing.extend(expected.difference(pd.DatetimeIndex(q.date)))

            if name=="GOOGLE_ARCO":
                # Only retrieve missing dates in the recent 45-day window.
                if current.empty: continue
                recent_start=max(first,end-pd.Timedelta(days=44))
                recent_missing=[d for d in missing if d>=recent_start]
                if not recent_missing:
                    continue
                start=min(recent_missing)

            elif name=="EDH" and name!=enabled[0] and not missing:
                continue

            elif missing:
                if not bootstrap and min(missing)<cutoff-pd.Timedelta(days=150):
                    print("Historical coverage incomplete; use bootstrap",flush=True)
                    continue
                start=min(min(missing),end-pd.Timedelta(days=120))
                start=max(first,start)

            else:
                # ERA5T revisions are reconciled repeatedly over a four-month window.
                start=max(first,end-pd.Timedelta(days=120))

            # EDH only needs to repeat its historical tail when its archive advances.
            if name=="EDH" and not missing and "source" in current:
                prior=current[current.source=="EDH"]
                if not prior.empty and all(prior[prior.location==loc].date.max()>=end for loc in locations):
                    continue

            while start<=end:
                if time.monotonic()>deadline:
                    raise TimeoutError("Refresh time budget reached; rerun bootstrap")

                span=7 if name=="GOOGLE_ARCO" else 365 if name=="EDH" else 365*5
                stop=min(end,start+pd.Timedelta(days=span-1))

                print(name,start.date(),stop.date(),flush=True)

                new=retry(
                    lambda:extract(ds,start,stop,locations),
                    name+" read"
                )

                if new.empty:
                    raise ValueError("No complete hourly days returned")

                # Confirm provider consistency on overlap; do not silently mix incompatible grids.
                existing=read_daily()
                overlap=new.merge(
                    existing,
                    on=["location","date"],
                    suffixes=("_new","_old")
                )

                if not overlap.empty:
                    other=overlap[
                        ~overlap.source.eq(name)
                        & ~overlap.source.str.contains("unknown",na=False)
                    ]

                    if not other.empty and any(
                        (other[k+"_new"]-other[k+"_old"]).abs().median()>0.5
                        for k in ("tmax","tmin","tmean")
                    ):
                        raise ValueError("Cross-provider temperature mismatch")

                new["source"]=name

                if name in ("EDH","GOOGLE_ARCO"):
                    protected_sources=["CDS_ARCO"] if name=="EDH" else ["EDH","CDS_ARCO"]
                    protected=existing[existing.source.isin(protected_sources)]

                    new=new.merge(
                        protected[["location","date"]],
                        on=["location","date"],
                        how="left",
                        indicator=True
                    )

                    new=new[new._merge=="left_only"].drop(columns="_merge")

                if not new.empty:
                    save_daily(new)

                start=stop+pd.Timedelta(days=1)

        except Exception as exc:
            failures.append(name)
            print(name,"unavailable:",type(exc).__name__,flush=True)

        finally:
            if ds is not None:
                ds.close()

    saved=read_daily()

    status={
        "refresh_utc":pd.Timestamp.now(tz="UTC").isoformat(),
        "cutoff":str(cutoff.date()),
        "sources_enabled":enabled,
        "sources_attempted":attempted,
        "sources_skipped":skipped,
        "failed_sources":failures,
        "locations":{}
    }

    for loc in locations:
        q=saved[saved.location==loc]
        latest=q.date.max()
        missing=len(expected_full.difference(pd.DatetimeIndex(q.date)))

        status["locations"][loc]={
            "latest":str(latest.date()) if pd.notna(latest) else None,
            "missing_days":missing,
            "sources":q.source.value_counts().to_dict()
        }

    FILE.parent.mkdir(exist_ok=True)

    FILE.parent.joinpath("source_status.json").write_text(
        json.dumps(status,indent=2)
    )

    if saved.empty or not enabled or any(
        v["missing_days"]!=0 or v["latest"] is None
        for v in status["locations"].values()
    ):
        raise RuntimeError(
            "Refresh incomplete; successful data retained. "
            "Inspect source status and rerun as needed."
        )

    if failures:
        print("WARNING: unavailable providers:", ", ".join(failures), flush=True)

    print("ERA5 coverage complete through", cutoff.date(), flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--bootstrap",action="store_true")
    p.add_argument("--import-raw")
    a=p.parse_args()

    if a.import_raw:
        import_raw(a.import_raw)
    else:
        update(a.bootstrap)
