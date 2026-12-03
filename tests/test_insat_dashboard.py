import io
import json
from pathlib import Path
from zipfile import ZipFile

from streamlit.testing.v1 import AppTest

from test_insat import observation


def test_local_series_download_survives_rerun_and_changes_with_selection(tmp_path, monkeypatch):
    for name, clock in [("first", "00:00"), ("second", "00:30"), ("third", "01:00")]:
        observation(tmp_path / f"{name}.h5", clock)
    monkeypatch.setenv("SATFLOW_INSAT_DIR", str(tmp_path))
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "dashboard/app.py"), default_timeout=90)
    app.run()
    app.sidebar.radio[0].set_value("INSAT series").run()
    app.sidebar.selectbox[0].set_value("Linear blend").run()
    next(w for w in app.checkbox if w.label == "Score withheld 30-minute observations").uncheck()
    next(w for w in app.button if w.label == "Process INSAT series").click().run()
    assert not app.exception and not app.error
    app.run()
    with ZipFile(io.BytesIO(app.session_state["insat_result"])) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        assert len(manifest["generated"]) == 2
        assert manifest["withheld_reference_count"] == 0
        assert "withheld/report.html" not in archive.namelist()
    next(w for w in app.radio if w.label == "Output interval (minutes)").set_value(7.5).run()
    assert "insat_result" not in app.session_state
