from pathlib import Path

import cv2
import numpy as np
import xarray as xr


def scene(seed,t,size=96):
    rng = np.random.default_rng(seed)
    y,x = np.indices((size,size),dtype='float32')
    temp = np.full_like(x,290)
    for _ in range(7):
        cx,cy = rng.uniform(0,size,2)
        dx,dy = rng.uniform(-12,12,2)
        radius = rng.uniform(4,16)
        blob = np.exp(-((x-cx-t*dx)**2+(y-cy-t*dy)**2)/(2*radius**2))
        temp -= rng.uniform(5,22)*blob*(1+t*rng.uniform(-.4,.4))
    return temp


def write_demo(folder):
    folder = Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    for i in range(7):
        dt = np.datetime64("2025-05-30T00:00")+np.timedelta64(i*10,"m")
        arr = scene(410,i/2)
        ds = xr.Dataset({"brightness_temperature":(("y","x"),arr,{"units":"K"})},
                        coords={"time":dt,"y":np.arange(arr.shape[0]),"x":np.arange(arr.shape[1])},
                        attrs={"platform_ID":"synthetic","channel":"synthetic"})
        ds.to_netcdf(folder/f"demo_{i:02}.nc",engine="scipy")
