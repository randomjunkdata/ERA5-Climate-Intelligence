import unittest
from unittest.mock import patch
from types import SimpleNamespace
import pandas as pd
import numpy as np
from cloud import last_complete_date, extract
class TestCloud(unittest.TestCase):
    def test_google_metadata_cutoff(self):
        da=SimpleNamespace(dims=("time",), attrs={"units":"K"})
        class Array:
            dims=da.dims; attrs=da.attrs
            def __getitem__(self,k):
                return SimpleNamespace(values=np.array(["2026-12-31T23:00"],dtype="datetime64[h]"))
        class Dataset(dict):
            attrs={"valid_time_stop_era5t":"2026-11-30T16:00:00"}
        self.assertEqual(last_complete_date(Dataset(t2m=Array()),"GOOGLE_ARCO"),pd.Timestamp("2026-11-29"))
    def test_extract_grid_and_utc(self):
        try: import xarray as xr
        except ImportError: self.skipTest("xarray not installed locally")
        times=pd.date_range("2026-01-01",periods=48,freq="h")
        ds=xr.Dataset({"t2m":(("valid_time","latitude","longitude"),(273.15+np.arange(48)%24)[:,None,None],{"units":"K"})},coords={"valid_time":times,"latitude":[28.75],"longitude":[77.]})
        q=extract(ds,pd.Timestamp("2026-01-01"),pd.Timestamp("2026-01-02"),{"Delhi":(28.75,77.)})
        self.assertEqual(len(q),2); self.assertAlmostEqual(q.tmax.iloc[0],23)
        with self.assertRaises(ValueError):extract(ds,pd.Timestamp("2026-01-01"),pd.Timestamp("2026-01-02"),{"Delhi":(28.25,77.)})
    def test_bootstrap_and_source_labels(self):
        import ingest
        import tempfile
        from pathlib import Path
        from unittest.mock import Mock
        def fake_extract(ds,start,end,locations):
            return pd.DataFrame([{"location":loc,"date":date,"tmax":40,"tmin":20,"tmean":30} for loc in locations for date in pd.date_range(start,end)])
        today=pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
        with tempfile.TemporaryDirectory() as td:
            conf={**ingest.C,"first_year":today.year}
            with patch.object(ingest,"FILE",Path(td)/"era5_daily.csv"), patch.object(ingest,"C",conf), patch.dict("os.environ",{"EDH_API_KEY":"mock","CDS_KEY":"","ENABLE_GOOGLE_ARCO":"false"}), patch("cloud.open_source",return_value=Mock()), patch("cloud.last_complete_date",return_value=today-pd.Timedelta(days=6)), patch("cloud.extract",side_effect=fake_extract):
                # The source status path follows FILE in production.
                ingest.update(True)
                x=ingest.read_daily()
                self.assertEqual(set(x.source),{"EDH"})
                self.assertFalse(x.duplicated(["location","date"]).any())
                self.assertEqual(x.date.max(),today-pd.Timedelta(days=6))
