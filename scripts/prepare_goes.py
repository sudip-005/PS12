"""Crop genuine GOES-19 ABI C13 Level 1b scans into time-blocked train/test folders."""
import argparse
from pathlib import Path

import numpy as np
import xarray as xr

from satflow.data.nc_io import open_satellite_frame


def prepare(source, output, roi):
    paths = sorted(Path(source).glob("OR_ABI-L1b-RadF-M6C13_G19_*.nc"))
    if len(paths)<13:
        raise ValueError("Need at least 13 consecutive C13 scans for two blocks and an embargo")
    row,col,h,w = roi
    if min(row,col)<0 or min(h,w)<8:
        raise ValueError("Invalid crop")
    output = Path(output)
    cut = (len(paths)-7)//2
    for index,path in enumerate(paths):
        if cut <= index < cut+7:
            continue
        split = "train" if index<cut else "test"
        with xr.open_dataset(path) as ds:
            if row+h>ds.sizes["y"] or col+w>ds.sizes["x"]:
                raise ValueError("Crop exceeds scan coverage")
            keys = ["Rad","DQF","band_id","goes_imager_projection","planck_fk1","planck_fk2","planck_bc1","planck_bc2"]
            crop = ds[keys].isel(y=slice(row,row+h),x=slice(col,col+w)).load()
        dest = output/split/path.name
        dest.parent.mkdir(parents=True,exist_ok=True)
        # A temporary file permits use of the same calibration and quality checks as inference.
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as tmp:
            raw = Path(tmp)/path.name
            crop.to_netcdf(raw)
            frame = open_satellite_frame(raw)
        product = frame.dataset.assign_coords(time=frame.time)
        start = path.name.split("_s")[1]
        product.attrs.update(source_file=path.name,
            source_url=f"https://noaa-goes19.s3.amazonaws.com/ABI-L1b-RadF/{start[:4]}/{start[4:7]}/{start[7:9]}/{path.name}",
            crop_y=row,crop_x=col)
        for v in product.variables:
            product[v].encoding = {}
        product.to_netcdf(dest,engine="scipy")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--source",required=True)
    parser.add_argument("--output",required=True)
    parser.add_argument("--roi",nargs=4,type=int,default=[1900,2300,256,256])
    args=parser.parse_args()
    prepare(args.source,args.output,args.roi)
