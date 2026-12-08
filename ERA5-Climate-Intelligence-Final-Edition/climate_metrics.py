"""Pure research metrics; no network or training dependencies."""
import numpy as np
import pandas as pd

VARS=["tmax","tmin"]
EVENTS=["44","45","heat","cold","cold_day","warm_night"]
def normal_table(d):
    q=d.loc["1991":"2020",VARS]
    expected=pd.date_range("1991-01-01","2020-12-31")
    if (q.reindex(expected).notna().groupby(expected.year).mean()<.95).any().any():
        raise ValueError("Insufficient 1991–2020 normal coverage")
    key=q.index.strftime("%m-%d")
    calendar=pd.date_range("2000-01-01","2000-12-31").strftime("%m-%d")
    return q.groupby(key).mean().reindex(calendar).interpolate().values

def normal_at(n,dates):
    return n[pd.to_datetime("2000-"+pd.DatetimeIndex(dates).strftime("%m-%d")).dayofyear-1]

def classify(t,n):
    # IMD plains station-day criteria, applied indicatively to ERA5 UTC grid days.
    x,y=np.asarray(t)[...,0],np.asarray(t)[...,1]
    a,b=x-n[...,0],y-n[...,1]
    # IMD thresholds quoted to 0.1 C: round departures to 1 decimal.
    a,b=np.round(a,1),np.round(b,1)
    heat=np.where((x>=47)|((x>=40)&(a>=6.5)),2,np.where((x>=45)|((x>=40)&(a>=4.5)),1,0))
    cold=np.where((y<=2)|((y<=10)&(b<=-6.5)),2,np.where((y<=4)|((y<=10)&(b<=-4.5)),1,0))
    cd=np.where((y<=10)&(a<=-6.5),2,np.where((y<=10)&(a<=-4.5),1,0))
    wn=np.where((x>=40)&(b>=6.5),2,np.where((x>=40)&(b>=4.5),1,0))
    return {"44":x>=44,"45":x>=45,"heat":heat,"cold":cold,"cold_day":cd,"warm_night":wn}

def climatology_prob(d,n):
    q=d.loc["1991":"2020",VARS].dropna()
    k=pd.to_datetime("2000-"+q.index.strftime("%m-%d")).dayofyear.to_numpy()-1
    c=classify(q.values,n[k])
    p={}
    for e in EVENTS:
        p[e]=np.array([np.mean(c[e][np.minimum(abs(k-i),366-abs(k-i))<=7]>0) for i in range(366)])
    return p

def event_score(actual,predicted,prob=None,clim=None):
    a=np.asarray(actual,dtype=bool); p=np.asarray(predicted,dtype=bool)
    hits=int((a&p).sum()); misses=int((a&~p).sum()); false=int((~a&p).sum())
    result=dict(n=len(a),hits=hits,misses=misses,false=false,pod=hits/(hits+misses) if hits+misses else None,far=false/(hits+false) if hits+false else None,bss=None)
    if prob is not None and clim is not None:
        pr=np.asarray(prob,float); cl=np.asarray(clim,float); m=np.isfinite(pr)&np.isfinite(cl)
        if m.any():
            bs=float(np.mean((pr[m]-a[m])**2)); ref=float(np.mean((cl[m]-a[m])**2))
            result.update(brier=bs,brier_ref=ref,prob_n=int(m.sum()),bss=1-bs/ref if ref>1e-12 else None)
    return result

def segments(y,min_size=5):
    """Exact optimal partitioning of mean shifts with BIC-like SSE penalty.
    Not a causal test or proof of anthropogenic attribution."""
    y=np.asarray(y,float); N=len(y)
    if N<2*min_size:return []
    c=np.r_[0,np.cumsum(y)]; q=np.r_[0,np.cumsum(y*y)]
    variance=max(float(np.var(np.diff(y))/2),.03**2)
    penalty=3*variance*np.log(N)
    cost=np.full(N+1,np.inf);cost[0]=-penalty; prev=np.full(N+1,-1,int)
    for j in range(min_size,N+1):
        for i in range(0,j-min_size+1):
            if not np.isfinite(cost[i]):continue
            sse=q[j]-q[i]-(c[j]-c[i])**2/(j-i)
            v=cost[i]+sse+penalty
            if v<cost[j]:cost[j]=v;prev[j]=i
    ends=[N]; j=N
    while prev[j]>0:j=prev[j];ends.append(j)
    ends=sorted([0]+ends)
    return [(i,j,float(y[i:j].mean())) for i,j in zip(ends,ends[1:])]

def cusum_recent(d,n):
    # Sequential, fixed-reference standardized anomalies; reset each alarm.
    if d.empty:return {}
    hist=d.loc["1991":"2020",VARS].dropna()
    scale=np.maximum((hist.values-normal_at(n,hist.index)).std(0),.1)
    z=d[VARS].tail(90); an=z.values-normal_at(n,z.index)
    result={}
    for j,v in enumerate(VARS):
        pos=neg=0.; last=None
        for day,a in zip(z.index,an[:,j]):
            if not np.isfinite(a):pos=neg=0.;continue
            p=a/scale[j];pos=max(0,pos+p-.5);neg=min(0,neg+p+.5)
            if pos>=5 or neg<=-5:
                last={"date":str(day.date()),"direction":"warmer" if pos>=5 else "cooler"}
                pos=neg=0.
        result[v]=last
    return result
