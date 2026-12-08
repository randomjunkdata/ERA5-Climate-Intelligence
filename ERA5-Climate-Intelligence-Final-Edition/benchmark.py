"""Independent ECMWF products; never imported by model training."""
import os
import pandas as pd
import numpy as np

def get(lat,lon,seasonal=False):
    import requests
    api="seasonal-api.open-meteo.com/v1/seasonal" if seasonal else "api.open-meteo.com/v1/forecast"
    params={"latitude":lat,"longitude":lon,"timezone":"GMT","temperature_unit":"celsius","daily":"temperature_2m_max" if seasonal else "temperature_2m_max,temperature_2m_min","models":"ecmwf_seas5_ensemble_mean" if seasonal else "ecmwf_ifs"}
    if not seasonal: params["forecast_days"]=15
    if os.environ.get("OPEN_METEO_API_KEY"):
        api="customer-"+api
        params["apikey"]=os.environ["OPEN_METEO_API_KEY"]
    r=requests.get("https://"+api,params=params,timeout=90)
    if r.status_code in (429,500,502,503,504):
        import time; time.sleep(5); r=requests.get("https://"+api,params=params,timeout=90)
    if not r.ok: raise RuntimeError(f"Forecast API status {r.status_code}")
    j=r.json(); d=j["daily"]
    keys=[k for k in d if k.startswith("temperature_2m_max")]
    if len(keys)!=1: raise ValueError("Unexpected daily response fields; require single model/ensemble mean")
    x=pd.DataFrame({"date":pd.to_datetime(d["time"]),"value":pd.to_numeric(d[keys[0]],errors="coerce")}).dropna()
    if x.empty or not x.value.between(-60,70).all(): raise ValueError("Invalid benchmark temperatures")
    if not seasonal:
        mins=[k for k in d if k.startswith("temperature_2m_min")]
        if len(mins)==1:
            mn=pd.Series(pd.to_numeric(d[mins[0]],errors="coerce"),index=pd.to_datetime(d["time"]))
            x["minimum"]=x.date.map(mn)
            x.loc[~x["minimum"].between(-60,70),"minimum"]=np.nan
    return x

def weekly_seasonal(x):
    # SEAS5 mean of member daily maxima, then weekly average. Not probability of crossing threshold.
    x=x.copy(); x["week"]=x.date.dt.to_period("W-SUN").dt.start_time
    return [{"date":str(k.date()),"value":round(g.value.mean(),2),"days":len(g)} for k,g in x.groupby("week") if len(g)==7]
