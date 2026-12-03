"""Exercise the installed wheel from a temporary working directory."""
import argparse
import hashlib
from importlib.metadata import distribution
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image
from streamlit.testing.v1 import AppTest

import satflow
from satflow.data.nc_io import open_satellite_frame


def verify():
    dist = distribution("satflow-interp")
    files = {Path(dist.locate_file(f)).resolve() for f in dist.files}
    if Path(satflow.__file__).resolve() not in files:
        raise RuntimeError("SatFlow was imported from outside the installed distribution")
    app, = [p for p in files if p.as_posix().endswith("share/satflow/dashboard/app.py")]
    example = app.parents[1] / "examples" / "goes19"
    samples = sorted(example.glob("*.nc"))
    assert len(samples) == 3
    cli = shutil.which("satflow", path=str(Path(sys.executable).parent))
    if not cli:
        raise RuntimeError("The active environment has no satflow executable")
    with tempfile.TemporaryDirectory() as folder:
        before = Path.cwd()
        try:
            os.chdir(folder)
            subprocess.run([cli, "sequence", "--input", str(example), "--output", "run",
                            "--references", "--minutes", "20", "--method", "motion"], check=True)
            midpoint, = Path("run").glob("*.nc")
            frame = open_satellite_frame(midpoint)
            assert frame.time == open_satellite_frame(samples[1]).time
            assert frame.array.shape == (256, 256) and np.isfinite(frame.array).any()
            assert frame.dataset.attrs["satflow_method"] == "motion"
            with Image.open("run/comparison.gif") as gif:
                assert gif.n_frames == 3
            at = AppTest.from_file(str(app), default_timeout=120).run()
            assert not at.exception and at.sidebar.radio[0].value == "INSAT series"
            at.sidebar.radio[0].set_value("Sequence playback").run()
            next(b for b in at.button if b.label == "Generate time-lapse").click().run()
            assert not at.exception and not at.error, [e.value for e in at.error]
            assert any(b.label == "Download frames and results" for b in at.get("download_button"))
        finally:
            os.chdir(before)
    assets = [*samples, *(Path(satflow.__file__).parent / "models").glob("*.pt")]
    return {"version": dist.version, "python": sys.version, "platform": sys.platform,
            "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in assets}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    evidence = json.dumps(verify(), indent=2)
    if args.output:
        args.output.write_text(evidence, encoding="utf-8")
    print(evidence)
