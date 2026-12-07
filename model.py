"""Temperature-only direct multi-horizon supervised forecasting. No external API features."""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingRegressor

def calendar(d):
    return np.asarray((d.month-1)*31+d.day-1,dtype=int)

def normal_curve(s):
    k=calendar(s.index)
    return pd.Series(s.values,index=k).groupby(level=0).mean().reindex(range(372)).interpolate(limit_direction="both").rolling(15,center=True,min_periods=1).mean().values

def features(d,norm):
    t=d.tmax; an=t-norm[calendar(d.index)]
    f=pd.DataFrame({"max":t,"min":d.tmin,"mean":d.tmean,"anomaly":an})
    for w in (3,7,14,30):
        f[f"mean{w}"]=t.rolling(w).mean()
        f[f"anomaly{w}"]=an.rolling(w).mean()
        f[f"change{w}"]=t-t.shift(w)
    return f

def matrix(f,norm,h):
    dates=f.index+pd.Timedelta(days=h); k=calendar(dates); angle=2*np.pi*dates.dayofyear/365.25
    x=f.copy(); x["lead"]=h; x["sin"]=np.sin(angle); x["cos"]=np.cos(angle); x["normal"]=norm[k]
    return x,dates

def training(d,f,norm,maxlead):
    a=[]
    for h in range(1,maxlead+1):
        x,dates=matrix(f,norm,h)
        x["target_date"]=dates; x["origin_date"]=f.index
        x["y"]=d.tmax.reindex(dates).values
        a.append(x)
    return pd.concat(a,ignore_index=True).dropna()

def scores(y,p):
    e=np.asarray(p)-np.asarray(y)
    return {"n":len(e),"mae":float(np.mean(abs(e))),"rmse":float(np.sqrt(np.mean(e**2))),"bias":float(np.mean(e)),"within1":float(np.mean(abs(e)<=1)),"within2":float(np.mean(abs(e)<=2))}

def fit_predict(d,issue,c):
    d=d.asfreq("D")
    expected=pd.date_range(f'{c["first_year"]}-01-01',f'{c["calibration_end"]}-12-31')
    completeness=d.tmax.reindex(expected).notna().groupby(expected.year).mean()
    if (completeness<.95).any(): raise ValueError("Historical coverage below 95% in a training/selection/calibration year; bootstrap missing days")
    norm=normal_curve(d.loc[:str(c["train_end"])].tmax.dropna())
    f=features(d,norm)
    m=training(d,f,norm,c["max_effective_lead"])
    cols=[x for x in m if x not in ("target_date","origin_date","y")]
    year=m.target_date.dt.year
    train=m[year<=c["train_end"]]; select=m[(year>c["train_end"])&(year<=c["selection_end"])]
    cal=m[(year>c["selection_end"])&(year<=c["calibration_end"])]
    test=m[year>c["calibration_end"]]
    if min(map(len,[train,select,cal,test]))<1000: raise ValueError("Insufficient independent training/selection/calibration/test data")
    # Lead-weighted validation on heat-season targets; compare against climatology and persistence.
    candidates={"Climatology":None,"Persistence":None,"Ridge":make_pipeline(StandardScaler(),Ridge(alpha=10)),
                "Gradient boosting":HistGradientBoostingRegressor(max_iter=90,max_leaf_nodes=15,learning_rate=.1,random_state=7)}
    def pred(name,model,z):
        if name=="Climatology": return z["normal"].to_numpy()
        if name=="Persistence": return z["max"].to_numpy()
        return model.predict(z[cols])
    sm=select[select.target_date.dt.month.isin(c["season_months"]) & select.lead.between(c["era5_lag_days"]+1,c["era5_lag_days"]+c["forecast_days"])]
    rank={}
    for name,model in candidates.items():
        if model is not None: model.fit(train[cols],train.y)
        rank[name]=scores(sm.y,pred(name,model,sm))
    winner=min(rank,key=lambda n:rank[n]["mae"]); model=candidates[winner]
    # Keep fitted model frozen after selection; untouched calibration and test periods.
    cal=cal.copy(); cal["residual"]=cal.y-pred(winner,model,cal)
    def dist(h,date):
        z=cal[(cal.lead==h)&(cal.target_date.dt.month.isin(c["season_months"])== (date.month in c["season_months"]))]
        return z.residual.values
    test=test.copy(); test["pred"]=pred(winner,model,test)
    evaluation=[]
    for h,g in test.groupby("lead"):
        g=g[g.target_date.dt.month.isin(c["season_months"])]
        if g.empty: continue
        r=dist(h,pd.Timestamp("2027-05-01"))
        point=g.pred.to_numpy()+np.median(r)
        y=g.y.to_numpy()
        z=scores(y,point); z["effective_lead"]=int(h); z["interval80_coverage"]=float(np.mean((y>=g.pred+np.quantile(r,.1))&(y<=g.pred+np.quantile(r,.9))))
        for t in c["thresholds"]:
            p=(g.pred.values[:,None]+r[None,:]>=t).mean(axis=1); event=y>=t
            z[f"brier{t}"]=float(np.mean((p-event)**2)); z[f"events{t}"]=int(event.sum())
            z[f"calibration{t}"]=[{"n":int(mask.sum()),"predicted":float(p[mask].mean()),"observed":float(event[mask].mean())} for lo,hi in [(0,.2),(.2,.4),(.4,.6),(.6,.8),(.8,1.01)] if (mask:=(p>=lo)&(p<hi)).any()]
        evaluation.append(z)
    last=f.dropna().index.max()
    if pd.isna(last): raise ValueError("Missing continuous recent 31-day temperature sequence")
    rows=[]; raw_by_lead={}
    for step in range(1,c["forecast_days"]+1):
        date=issue+pd.Timedelta(days=step); h=(date-last).days
        if not 1<=h<=c["max_effective_lead"]: continue
        x,_=matrix(f.loc[[last]],norm,h); raw=float(pred(winner,model,x)[0]); r=dist(h,date)
        if len(r)<100: continue
        raw_by_lead[h]=raw
        samp=raw+r
        row={"date":str(date.date()),"lead":step,"effective_lead":h,"v7":float(np.median(samp)),"low":float(np.quantile(samp,.1)),"high":float(np.quantile(samp,.9)),"normal":float(norm[calendar(pd.DatetimeIndex([date]))[0]]),"calibration_n":len(r)}
        for t in c["thresholds"]: row[f"p{t}"]=float(np.mean(samp>=t))
        rows.append(row)
    # Rolling 7-day joint exceedance probabilities: preserve residual dependence
    # by sampling historical forecast origins with all seven leads available.
    for i in range(len(rows)-6):
        window=rows[i:i+7]
        if any(b["lead"]-a["lead"]!=1 for a,b in zip(window,window[1:])): continue
        leads=[r["effective_lead"] for r in window]
        pivot=cal[cal.lead.isin(leads)].pivot(index="origin_date",columns="lead",values="residual").reindex(columns=leads).dropna()
        for lead,row in zip(leads,window):
            dates=pivot.index+pd.Timedelta(days=lead)
            pivot=pivot[dates.month.isin(c["season_months"])==(pd.Timestamp(row["date"]).month in c["season_months"])]
        if len(pivot)<100: continue
        paths=pivot.to_numpy()+np.array([raw_by_lead[h] for h in leads])
        weekly={"end":window[-1]["date"],"n":len(paths)}
        for t in c["thresholds"]:
            count=(paths>=t).sum(axis=1)
            weekly[f"p{t}"]=float(np.mean(count>=1))
            weekly[f"p{t}_3days"]=float(np.mean(count>=3))
            weekly[f"p{t}_5days"]=float(np.mean(count>=5))
            weekly[f"expected_days{t}"]=float(count.mean())
        window[0]["weekly"]=weekly
    return rows,winner,rank,evaluation,norm,last,f
