"""ERA5-only temperature models. All targets and dates use UTC."""
import math
from climate_metrics import normal_table, normal_at as standard_at, classify, climatology_prob, event_score, EVENTS
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.neural_network import MLPRegressor

H = 35
L = 30
NAMES = ["Climatology", "Persistence", "Ridge", "Random Forest", "Extra Trees",
         "Gradient Boosting", "XGBoost", "LightGBM", "MLP", "LSTM", "GRU"]
VARS = ["tmax", "tmin"]

def normals(d, end):
    q = d.loc[:end, VARS]
    # Calendar month/day, with February 29 interpolated when absent.
    key = q.index.strftime("%m-%d")
    days = pd.date_range("2000-01-01", "2000-12-31").strftime("%m-%d")
    a = q.groupby(key).mean().reindex(days).interpolate().bfill().ffill().values
    return np.mean([np.roll(a, i, axis=0) for i in range(-7, 8)], axis=0)

def normal_at(n, dates):
    idx = pd.DatetimeIndex(dates)
    return n[pd.to_datetime("2000-" + idx.strftime("%m-%d")).dayofyear-1]

def arrays(d, n):
    # 30 preceding days including origin. Raw anomalies, trends and calendar.
    t = d[VARS].values
    a = t - normal_at(n, d.index)
    seq = np.lib.stride_tricks.sliding_window_view(a, L, axis=0).transpose(0,2,1)
    ix = np.arange(L-1,len(d))
    angle = 2*np.pi*d.index[ix].dayofyear.to_numpy()/365.25
    seq = np.concatenate([seq, np.broadcast_to(np.stack([np.sin(angle),np.cos(angle)],1)[:,None,:], (len(ix),L,2))], axis=2)
    features = np.concatenate([seq[:,-1,:],seq[:,-3:,:2].mean(1),seq[:,-7:,:2].mean(1),
        seq[:,-14:,:2].mean(1),seq[:,:,:2].mean(1),seq[:,-1,:2]-seq[:,-8,:2],seq[:,-7:,:2].reshape(len(ix),-1)],1)
    targets = np.full((len(ix),H,2),np.nan)
    actual = targets.copy(); normal = targets.copy()
    for h in range(1,H+1):
        dt = d.index[ix]+pd.to_timedelta(h,unit="D")
        normal[:,h-1]=normal_at(n,dt)
        y=d[VARS].reindex(dt).values
        actual[:,h-1]=y; targets[:,h-1]=y-normal[:,h-1]
    return dict(dates=d.index[ix],x=features,seq=seq,y=targets,actual=actual,normal=normal,valid=np.isfinite(seq).all((1,2)))

def pooled(x):
    n=len(x)
    return np.column_stack([np.repeat(x,H,axis=0),np.tile(np.arange(1,H+1)/H,n)])

class Recurrent:
    def __init__(self, kind): self.kind=kind
    def fit(self, seq, y):
        import torch
        from torch import nn
        torch.manual_seed(7); torch.set_num_threads(2)
        class Net(nn.Module):
            def __init__(self,kind):
                super().__init__()
                self.rnn=getattr(nn,kind)(4,24,batch_first=True)
                self.out=nn.Linear(24,H*2)
            def forward(self,x):
                z,_=self.rnn(x); return self.out(z[:,-1]).reshape(-1,H,2)
        self.net=Net(self.kind)
        x=torch.tensor(seq/5,dtype=torch.float32); z=torch.tensor(y/5,dtype=torch.float32)
        opt=torch.optim.Adam(self.net.parameters(),lr=.003)
        for _ in range(18):
            for batch in torch.randperm(len(x)).split(128):
                opt.zero_grad(); loss=((self.net(x[batch])-z[batch])**2).mean(); loss.backward(); opt.step()
        return self
    def predict(self,seq):
        import torch
        self.net.eval()
        with torch.no_grad(): return self.net(torch.tensor(seq/5,dtype=torch.float32)).numpy()*5

def fit_models(a, mask, optional=True, family="all"):
    x=a["x"][mask][::2]; seq=a["seq"][mask][::2]; y=a["y"][mask][::2]
    flat=y.reshape(len(y),-1)
    models={
        "Climatology":None,"Persistence":None,
        "Ridge":make_pipeline(StandardScaler(),Ridge(alpha=20)),
        "Random Forest":RandomForestRegressor(n_estimators=32,max_depth=11,min_samples_leaf=8,n_jobs=2,random_state=7),
        "Extra Trees":ExtraTreesRegressor(n_estimators=32,max_depth=12,min_samples_leaf=8,n_jobs=2,random_state=7),
        "MLP":make_pipeline(StandardScaler(),MLPRegressor(hidden_layer_sizes=(48,32),max_iter=120,random_state=7,early_stopping=False)),
    }
    errors={}
    if family=="neural": models={k:m for k,m in models.items() if k=="MLP"}
    if family=="classical": models.pop("MLP",None)
    for name,m in list(models.items()):
        if m is None: continue
        try: m.fit(x,flat)
        except Exception as e:
            errors[name]=type(e).__name__; del models[name]
    factories={"Gradient Boosting":lambda:HistGradientBoostingRegressor(max_iter=70,max_leaf_nodes=15,random_state=7)}
    if optional:
        try:
            from xgboost import XGBRegressor
            factories["XGBoost"]=lambda:XGBRegressor(n_estimators=90,max_depth=4,learning_rate=.08,n_jobs=2,random_state=7)
        except ImportError: errors["XGBoost"]="dependency unavailable"
        try:
            from lightgbm import LGBMRegressor
            factories["LightGBM"]=lambda:LGBMRegressor(n_estimators=90,num_leaves=15,n_jobs=2,verbosity=-1,random_state=7)
        except ImportError: errors["LightGBM"]="dependency unavailable"
    if family=="neural": factories={}
    px=pooled(x) if factories else None
    for name,factory in factories.items():
        try:
            models[name]=[factory().fit(px,y[:,:,v].ravel()) for v in range(2)]
        except Exception as e: errors[name]=type(e).__name__
    if optional and family!="classical":
        for kind in ("LSTM","GRU"):
            try: models[kind]=Recurrent(kind).fit(seq,y)
            except Exception as e: errors[kind]=f"{type(e).__name__}: {str(e)[:160]}"
    return models,errors

def predict(models,a,mask):
    x=a["x"][mask]; seq=a["seq"][mask]; n=a["normal"][mask]
    out={}
    for name,m in models.items():
        if name=="Climatology": p=n.copy()
        elif name=="Persistence": p=np.repeat((seq[:,-1,:2]+normal_at_origin(a,mask))[:,None,:],H,axis=1)
        elif isinstance(m,list): p=n+np.stack([m0.predict(pooled(x)).reshape(-1,H) for m0 in m],2)
        elif isinstance(m,Recurrent): p=n+m.predict(seq)
        else: p=n+m.predict(x).reshape(-1,H,2)
        # Enforce physical ordering.
        out[name]=np.stack([np.maximum(p[:,:,0],p[:,:,1]),np.minimum(p[:,:,0],p[:,:,1])],2)
    return out

def normal_at_origin(a,mask):
    # Recover the origin's climatology from the stored origin-normal array.
    return a["origin_normal"][mask]

def ensemble(p,w):
    # w is per-model vector of weights for max and min.
    out=sum(p[k]*np.asarray(w[k])[None,None,:] for k in w)
    return np.stack([np.maximum(out[:,:,0],out[:,:,1]),np.minimum(out[:,:,0],out[:,:,1])],2)

def score(y,p):
    e=np.asarray(p)-np.asarray(y)
    e=e[np.isfinite(e)]
    if not len(e): return None
    return dict(n=int(len(e)),mae=float(abs(e).mean()),bias=float(e.mean()),within1=float((abs(e)<=1).mean()),within2=float((abs(e)<=2).mean()))

def fit(d,issue,lag,optional=True):
    # Historical testing is fixed: train to 2020, tune 2021–23, calibrate 2024–25, test 2026.
    expected=pd.date_range("1986-01-01","2025-12-31")
    coverage=d[VARS].reindex(expected).notna().groupby(expected.year).mean()
    if (coverage<.95).any().any(): raise ValueError("ERA5 historical coverage below 95% in a reference year")
    n=normals(d,"2020-12-31")
    a=arrays(d,n); a["origin_normal"]=normal_at(n,a["dates"])
    dates=a["dates"]; complete=a["valid"] & np.isfinite(a["y"]).all((1,2))
    mask=complete & (dates+pd.Timedelta(days=H)<=pd.Timestamp("2020-12-31"))
    if mask.sum()<1000: raise ValueError("Insufficient ERA5 historical training data")
    models,errors=fit_models(a,mask,optional)
    sel=a["valid"] & (dates>=pd.Timestamp("2021-01-01")) & (dates+pd.Timedelta(days=H)<=pd.Timestamp("2023-12-31"))
    cal=a["valid"] & (dates>=pd.Timestamp("2024-01-01")) & (dates+pd.Timedelta(days=H)<=pd.Timestamp("2025-12-31"))
    test=a["valid"] & (dates>=pd.Timestamp("2026-01-01")) & (dates<=pd.Timestamp("2026-12-31"))
    # Simulated six-day availability lag, independent of current lag.
    sl=slice(6,27)
    sp=predict(models,a,sel); sy=a["actual"][sel]
    weights={}
    for k,p in sp.items():
        e=np.abs(p[:,sl]-sy[:,sl]); weights[k]=1/np.maximum(np.nanmean(e,axis=(0,1)),.1)**3
    denom=sum(weights.values()); weights={k:(v/denom).tolist() for k,v in weights.items()}
    cp=predict(models,a,cal); residual=a["actual"][cal]-ensemble(cp,weights)
    tp=predict(models,a,test) if test.any() else {}
    if tp: tp["Fixed ensemble"]=ensemble(tp,weights)
    evaluation=[]
    test_actual=a["actual"][test].copy()
    for h in range(1,H+1):
        test_actual[(dates[test]+pd.Timedelta(days=h))>pd.Timestamp("2026-12-31"),h-1,:]=np.nan
    for name,p in tp.items():
        for v,var in enumerate(VARS):
            for week in range(3):
                s=slice(6+7*week,13+7*week)
                m=score(test_actual[:,s,v],p[:,s,v])
                if m: evaluation.append(dict(model=name,var=var,week=week+1,**m))
    # 2026 independent event verification, same effective leads as MAE.
    standard=normal_table(d); probabilities=climatology_prob(d,standard)
    event_eval=[]
    if tp:
        pp=tp["Fixed ensemble"]
        for w in range(3):
            aa=[]; bb=[]; nn=[]; probs={e:[] for e in EVENTS}; refs={e:[] for e in EVENTS}
            for h in range(7+w*7,14+w*7):
                days=dates[test]+pd.Timedelta(days=h)
                valid=np.isfinite(test_actual[:,h-1,:]).all(1)
                for i in np.flatnonzero(valid):
                    day=days[i]; normal=standard_at(standard,[day])[0]
                    idx=(pd.Timestamp(2000,day.month,day.day).dayofyear-1)
                    cd=dates[cal]+pd.Timedelta(days=h)
                    dist=np.abs(cd.dayofyear.to_numpy()-day.dayofyear)
                    er=residual[np.minimum(dist,366-dist)<=45,h-1,:]
                    er=er[np.isfinite(er).all(1)]
                    a0=test_actual[i,h-1,:]; b0=pp[i,h-1,:]
                    aa.append(a0);bb.append(b0);nn.append(normal)
                    c=classify(b0+er,normal) if len(er) else {}
                    for e in EVENTS:
                        probs[e].append(float(np.mean(c[e]>0)) if len(er) else np.nan)
                        refs[e].append(probabilities[e][idx])
            if aa:
                ca=classify(np.array(aa),np.array(nn)); cb=classify(np.array(bb),np.array(nn))
                for e in EVENTS:
                    event_eval.append(dict(week=w+1,event=e,**event_score(ca[e]>0,cb[e]>0,probs[e],refs[e])))
    eligible=np.where(a["valid"])[0]
    if not len(eligible): raise ValueError("No complete 30-day ERA5 input sequence")
    idx=eligible[-1]; last=dates[idx]; current_lag=(issue-last).days
    if current_lag+21>H: raise ValueError("ERA5 too stale for full 21-day outlook; refresh data")
    live=np.arange(len(dates))==idx
    # Operational models use the most recent completed training period whose
    # targets are actually present in ERA5. Refit deterministically to avoid
    # committing large model files; the cutoff moves weekly/monthly, not daily.
    weekly=last-pd.Timedelta(days=(last.weekday()+1)%7)
    monthly=last.to_period("M").start_time-pd.Timedelta(days=1)
    if last.is_month_end: monthly=last
    operational=dict(models)
    cutoffs={}
    for family,cutoff in (("classical",weekly),("neural",monthly)):
        train=complete & (dates+pd.Timedelta(days=H)<=cutoff)
        fresh,fail=fit_models(a,train,optional,family)
        for k,m in fresh.items():
            if k in models:
                operational[k]=m
                if m is not None: cutoffs[k]=str(cutoff.date())
        for k,e in fail.items():
            if k in models: errors[k]="operational refit failed; historical model retained ("+e+")"
    for k,m in models.items():
        if m is not None and k not in cutoffs: cutoffs[k]="2020-12-31"
    live_p=predict(operational,a,live)
    return dict(last=last,lag=current_lag,base={k:v[0] for k,v in live_p.items()},weights=weights,
                residual=residual,cal_dates=dates[cal],evaluation=evaluation,event_eval=event_eval,errors=errors,training_cutoffs=cutoffs)
