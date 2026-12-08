import unittest
import numpy as np
import pandas as pd
from temperature_v8 import arrays, normals, normal_at, score, H
from run import adaptive_weights, live_metrics, verified

class TemperatureV8Test(unittest.TestCase):
    def test_features_causal(self):
        idx=pd.date_range("2000-01-01",periods=150)
        d=pd.DataFrame({"tmax":25+np.sin(np.arange(len(idx))),"tmin":15.},index=idx)
        norm=normals(d,"2000-02-15")
        a=arrays(d,norm)
        d.iloc[90:]=99
        b=arrays(d,norm)
        m=a["dates"]<idx[90]
        np.testing.assert_allclose(a["x"][m],b["x"][m])
        self.assertEqual(a["y"].shape[1:],(H,2))
        self.assertEqual(normal_at(norm,[pd.Timestamp("2024-02-29")]).shape,(1,2))
    def test_adaptation_requires_matched_dates(self):
        weights={"Ridge":[.5,.5],"Climatology":[.5,.5]}
        rows=[]
        for dt in pd.date_range("2026-11-01",periods=20):
            rows.append(dict(date=str(dt.date()),lead=1,models={k:{"tmax":30,"tmin":20} for k in weights},
                             base={"tmax":30,"tmin":20},adjusted={"tmax":29,"tmin":19},actual={"tmax":28,"tmin":18},
                             low={"tmax":26,"tmin":16},high={"tmax":32,"tmin":22},ecmwf={},p44=0.,p45=0.))
        w,n,b=adaptive_weights(rows[:14],weights,1,"tmax")
        self.assertEqual(b,0);self.assertEqual(n,14)
        w,n,b=adaptive_weights(rows,weights,1,"tmax")
        self.assertAlmostEqual(sum(w.values()),1);self.assertLess(b,0)
        m,_=live_metrics(rows)
        self.assertEqual(next(r for r in m if r["var"]=="tmax" and r["model"]=="adjusted")["mae"],1)
    def test_unavailable_truth_not_verified(self):
        d=pd.DataFrame({"tmax":[25],"tmin":[15]},index=pd.to_datetime(["2026-11-01"]))
        a=[{"issue_date":"2026-10-31","locations":{"Delhi":{"forecast":[{"date":"2026-11-01"},{"date":"2026-11-02"}]}}}]
        self.assertEqual(len(verified(a,"Delhi",d,pd.Timestamp("2026-11-08"))),1)
if __name__=="__main__":unittest.main()
