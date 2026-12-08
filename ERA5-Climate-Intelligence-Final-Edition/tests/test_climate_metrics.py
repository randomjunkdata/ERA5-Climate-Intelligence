import unittest
import numpy as np
import pandas as pd
from climate_metrics import classify, event_score, normal_table, normal_at, segments, cusum_recent
class ClimateMetricsTest(unittest.TestCase):
    def test_imd_plains_boundary(self):
        a=np.array([[39.9,25],[40,25],[45,25],[47,25],[25,4],[25,2],[20,10],[40,30]])
        n=np.array([[33,20],[35.5,20],[44,20],[46,20],[25,10],[25,10],[26.5,10],[40,25]])
        r=classify(a,n)
        np.testing.assert_array_equal(r["heat"],[0,1,1,2,0,0,0,0])
        self.assertEqual(r["cold"][4],1)
        self.assertEqual(r["cold"][5],2)
        self.assertEqual(r["cold_day"][6],2)
        self.assertEqual(r["warm_night"][7],1)
    def test_event_scores(self):
        r=event_score([1,1,0,0],[1,0,1,0],[.8,.4,.6,.1],[.5]*4)
        self.assertEqual(r["pod"],.5)
        self.assertEqual(r["far"],.5)
        self.assertAlmostEqual(r["bss"],1-((.2**2+.6**2+.6**2+.1**2)/4)/.25)
        r=event_score([0,0],[0,0],[0,0],[0,0])
        self.assertIsNone(r["pod"]);self.assertIsNone(r["far"]);self.assertIsNone(r["bss"])
    def test_reference_and_leap(self):
        idx=pd.date_range("1986-01-01","2026-12-02")
        d=pd.DataFrame({"tmax":np.where((idx.year>=1991)&(idx.year<=2020),30,99),"tmin":15},index=idx)
        n=normal_table(d)
        self.assertEqual(n.shape,(366,2))
        np.testing.assert_array_equal(normal_at(n,[pd.Timestamp("2024-02-29")]),[[30,15]])
    def test_mean_shift(self):
        s=segments(np.r_[np.zeros(20),np.ones(20)*2])
        self.assertEqual([x[:2] for x in s],[(0,20),(20,40)])
        self.assertEqual(len(segments(np.zeros(40))),1)
if __name__=="__main__": unittest.main()
