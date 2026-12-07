"""Read ERA5 mirrors directly; no queued CDS retrievals.

All sources use original 0.25-degree grid points and hourly UTC t2m.
Google is restricted to recent gaps because its store is spatially chunked.
"""
import base64
import os
import time
import numpy as np
import pandas as pd

EDH_URL = "https://data.earthdatahub.destine.eu/era5/era5-single-levels-atmosphere-v0.zarr"
ARCO_URL = "https://arco.datastores.ecmwf.int/cadl-arco-geo-002/arco/reanalysis_era5_single_levels/sfc/geoChunked.zarr"
GOOGLE_URL = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"

def retry(fn, label, attempts=3):
    for i in range(attempts):
        try:
            return fn()
        except Exception as exc:
            # Avoid printing credentials or authenticated request URLs.
            print(f"{label}: attempt {i+1}/{attempts}: {type(exc).__name__}", flush=True)
            if i+1 == attempts:
                raise RuntimeError(f"{label} failed ({type(exc).__name__})") from None
            time.sleep(5*2**i)

def open_source(name):
    import xarray as xr
    if name == "EDH":
        token = base64.b64encode(("edh:"+os.environ["EDH_API_KEY"]).encode()).decode()
        return xr.open_zarr(EDH_URL, chunks=None, consolidated=False,
                            storage_options={"headers":{"Authorization":"Basic "+token}})
    if name == "CDS_ARCO":
        return xr.open_zarr(ARCO_URL, chunks=None, consolidated=True,
                            storage_options={"headers":{"Authorization":"Bearer "+os.environ["CDS_KEY"]}})
    if name == "GOOGLE_ARCO":
        return xr.open_zarr(GOOGLE_URL, chunks=None, storage_options={"token":"anon"})
    raise ValueError("Unknown ERA5 source")

def temperature(ds):
    for name in ("t2m", "2m_temperature", "temperature_2m"):
        if name in ds:
            da=ds[name]
            if str(da.attrs.get("units","")).strip().lower() not in ("k","kelvin"):
                raise ValueError("Expected Kelvin in ERA5")
            return da
    raise ValueError("ERA5 t2m absent")

def time_dim(da):
    for key in ("valid_time","time"):
        if key in da.dims: return key
    raise ValueError("No ERA5 time axis")

def last_complete_date(ds, name):
    da=temperature(ds); axis=time_dim(da)
    last=pd.Timestamp(da[axis].values[-1])
    if name=="GOOGLE_ARCO":
        # The full coordinate axis may include data not yet populated.
        stop=ds.attrs.get("valid_time_stop_era5t") or ds.attrs.get("valid_time_stop")
        if not stop: raise ValueError("Missing Google ERA5 availability metadata")
        last=min(last,pd.Timestamp(stop).tz_localize(None))
    return last.normalize() - pd.Timedelta(days=int(last.hour!=23))

def extract(ds, start, end, locations):
    from ingest import aggregate
    da=temperature(ds); axis=time_dim(da)
    subset=da.sel({axis:slice(start,end+pd.Timedelta(hours=23))})
    parts=[]
    for loc,(lat,lon) in locations.items():
        lon_grid=lon%360 if float(da.longitude.min())>=0 else (lon+180)%360-180
        point=subset.sel(latitude=lat,longitude=lon_grid,method="nearest")
        if not np.isclose(float(point.latitude),lat) or not np.isclose(float(point.longitude),lon_grid):
            raise ValueError("Grid mismatch")
        # Squeeze only non-time singleton dimensions.
        for dim in tuple(point.dims):
            if dim!=axis and point.sizes[dim]==1:point=point.squeeze(dim,drop=True)
        if point.dims!=(axis,): raise ValueError("Unexpected temperature dimensions")
        index=pd.DatetimeIndex(point[axis].values)
        s=pd.Series(np.asarray(point.values,dtype=float)-273.15,index=index)
        parts.append(aggregate(s,loc))
    return pd.concat(parts,ignore_index=True)
