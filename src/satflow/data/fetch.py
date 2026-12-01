"""Download public NOAA GOES-19 C13 full-disk scans and save aligned NetCDF crops."""
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlencode
from urllib.request import urlopen
import shutil
import xml.etree.ElementTree as ET

import xarray as xr


def fetch_goes(day,hour,folder,roi):
    dt = datetime.strptime(day,"%Y-%m-%d")
    if not 0 <= hour <= 23:
        raise ValueError("Hour must be 0..23 UTC")
    base = "https://noaa-goes19.s3.amazonaws.com/"
    prefix = f"ABI-L2-CMIPF/{dt:%Y/%j}/{hour:02}/OR_ABI-L2-CMIPF-M6C13_G19"
    with urlopen(base+"?"+urlencode({"list-type":"2","prefix":prefix}),timeout=60) as response:
        keys = [node.text for node in ET.parse(response).findall(".//{*}Key")]
    if len(keys)<3:
        raise ValueError("Fewer than three C13 scans found in the requested hour")
    folder = Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    y,x,h,w = roi
    if min(y,x)<0 or min(h,w)<1:
        raise ValueError("Expected ROI row column height width")
    with TemporaryDirectory() as tmp:
        for key in sorted(keys):
            name = key.split("/")[-1]
            local = Path(tmp)/name
            with urlopen(base+key,timeout=120) as response, local.open("wb") as handle:
                shutil.copyfileobj(response,handle)
            with xr.open_dataset(local) as ds:
                if y+h>ds.sizes["y"] or x+w>ds.sizes["x"]:
                    raise ValueError("ROI exceeds scan dimensions")
                crop = ds[["CMI","DQF","goes_imager_projection","band_id"]].isel(y=slice(y,y+h),x=slice(x,x+w)).load()
                crop.attrs["source_url"] = base+key
                path = folder/name
                from tempfile import NamedTemporaryFile
                with NamedTemporaryFile(dir=folder,delete=False) as f:
                    partial = Path(f.name)
                try:
                    try:
                        crop.to_netcdf(partial)
                    except OSError:
                        crop.to_netcdf(partial,engine="scipy")
                    partial.replace(path)
                finally:
                    partial.unlink(missing_ok=True)
            local.unlink()
