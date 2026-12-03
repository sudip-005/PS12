"""Create reproducible non-overlapping time blocks from the June 19 GOES-19 scans."""
import argparse
import json
from pathlib import Path
import xarray as xr

from satflow.data.nc_io import read_dataset


# Fixed before evaluation. Coordinates are (row, column) on the native ABI grid.
REGIONS = {
    "central": (1900, 2300),
    "northwest": (1550, 1600),
    "equatorial": (2650, 2700),
    "northeast": (1600, 2950),
}


def prepare(source, output):
    paths = sorted(source.glob("OR_ABI-L1b-RadF-M6C13_G19_s2026170*.nc"))
    paths = [p for p in paths if p.name.split("_s")[1][:11] <= "20261700520"]
    if len(paths) != 33:
        raise ValueError("Expected the 33 scans listed in validation/goes19/sources.csv")
    groups = []
    for split, indices, regions in [
        ("train", range(9), ("central", "northwest", "equatorial")),
        ("validation", range(10, 13), ("central", "northwest", "equatorial")),
        ("test", range(20, 33), tuple(REGIONS)),
    ]:
        for region in regions:
            groups.append(dict(name=region, split=split, folder=f"{split}/{region}", minutes=10))
        for i in indices:
            path = paths[i]
            with xr.open_dataset(path) as ds:
                for region in regions:
                    y, x = REGIONS[region]
                    crop = ds.isel(y=slice(y,y+256), x=slice(x,x+256))
                    frame = read_dataset(crop, path)
                    product = frame.dataset.assign_coords(time=frame.time)
                    product.attrs.update(source_file=path.name, crop_y=y, crop_x=x)
                    for variable in product.variables:
                        product[variable].encoding = {}
                    dst = output / split / region / path.name
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    product.to_netcdf(dst, engine="scipy")
    (output/"study.json").write_text(json.dumps(groups, indent=2), encoding="utf-8")
    # The released model used all three training crops and central validation.
    release = [g for g in groups if g["split"] == "train" or g["name"] == "central"]
    (output/"release.json").write_text(json.dumps(release, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.source, args.output)
