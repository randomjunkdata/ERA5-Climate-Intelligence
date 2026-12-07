import unittest
import numpy as np
import pandas as pd
from ingest import aggregate
from research import longest,history
from model import features,normal_curve
class TestCore(unittest.TestCase):
    def test_hourly_complete(self):
        idx=pd.date_range("2025-01-01",periods=48,freq="h");s=pd.Series(np.arange(48)%24+10,index=idx)
        a=aggregate(s,"Delhi");self.assertEqual(len(a),2);self.assertEqual(a.tmax.iloc[0],33)
        self.assertEqual(len(aggregate(s.drop(idx[0]),"Delhi")),1)
    def test_run_length(self):
        self.assertEqual(longest([True,True,False,True]),2)
    def test_frequency_monotonic(self):
        i=pd.date_range("2000-01-01","2001-12-31"); d=pd.DataFrame({"tmax":42+3*np.sin(np.arange(len(i))/20)},index=i)
        h=history(d,pd.Timestamp("2002-01-01"),{"first_year":1986,"thresholds":[42,44,45],"target_year":2027})
        self.assertTrue(all(a["days"]>=b["days"] for a,b in zip(h["frequency"],h["frequency"][1:])))
        self.assertEqual(h["n"],2)
    def test_features_causal(self):
        i=pd.date_range("2000-01-01",periods=90);x=pd.DataFrame({"tmax":np.arange(90.),"tmin":0.,"tmean":1.},index=i)
        n=np.zeros(372);f=features(x,n);x.iloc[70:]=999;g=features(x,n)
        pd.testing.assert_frame_equal(f.iloc[:70],g.iloc[:70])
if __name__=="__main__":unittest.main()
