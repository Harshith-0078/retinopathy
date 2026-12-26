import nbformat
import pytest
from build_notebook import OUT, build
from fake_data import make_aptos


def test_notebook_matches_source():
    saved = nbformat.read(OUT, as_version=4)
    assert [c.source for c in saved.cells] == [c.source for c in build().cells], \
        "Run: python tools/build_notebook.py"


def test_notebook_runs_from_top_to_bottom(tmp_path, monkeypatch):
    nbclient = pytest.importorskip("nbclient")
    pytest.importorskip("ipykernel")
    make_aptos(tmp_path / "input" / "competitions" / "aptos2019-blindness-detection")
    monkeypatch.setenv("DRS_SMOKE", "1")
    monkeypatch.setenv("DRS_INPUT", str(tmp_path / "input"))
    monkeypatch.setenv("DRS_WORK", str(tmp_path / "work"))
    nb = nbformat.read(OUT, as_version=4)
    nbclient.NotebookClient(nb, timeout=300, kernel_name="python3").execute(cwd=str(tmp_path))
    run = tmp_path / "work" / "runs" / "baseline_mnv3_aptos"
    for name in ("best.pt", "last.pt", "history.csv", "split.csv", "report_val.json", "run_meta.json", "curves.png"):
        assert (run / name).exists(), name
    assert not (run / "report_test.json").exists(), "the test set must stay locked by default"
