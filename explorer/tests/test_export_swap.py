"""A full export replaces the site data only when it succeeds. These tests need no data.

Run: python -m pytest explorer/tests -q
"""

import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import export as E  # noqa: E402


@pytest.fixture()
def site(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    (data / "old.js").write_text("old")
    monkeypatch.setattr(E, "DATA", data)
    monkeypatch.setattr(E, "FIGURES", tmp_path / "figures")
    monkeypatch.setattr(E, "HERE", tmp_path)
    monkeypatch.setattr(E, "STEPS", ["meta"])
    monkeypatch.setattr(E.Export, "leak_check", lambda self: 0)
    return data


def test_failed_export_keeps_the_old_data(site, tmp_path, monkeypatch):
    def boom(self):
        self.put("half", {"x": 1})
        raise ValueError("step failed")

    monkeypatch.setattr(E.Export, "meta", boom)
    with pytest.raises(ValueError):
        E.main(["--root", str(tmp_path), "--paper", str(tmp_path)])
    assert sorted(p.name for p in site.iterdir()) == ["old.js"]
    assert not (tmp_path / "data.partial").exists()
    assert E.DATA == site


def test_export_that_fails_a_check_keeps_the_old_data(site, tmp_path, monkeypatch):
    monkeypatch.setattr(E.Export, "meta", lambda self: self.put("meta", {"x": 1}))
    monkeypatch.setattr(E.Export, "leak_check", lambda self: 1)
    assert E.main(["--root", str(tmp_path), "--paper", str(tmp_path)]) == 1
    assert sorted(p.name for p in site.iterdir()) == ["old.js"]
    assert not (tmp_path / "data.partial").exists()


def test_successful_export_replaces_the_data(site, tmp_path, monkeypatch):
    monkeypatch.setattr(E.Export, "meta", lambda self: self.put("meta", {"x": 1}))
    assert E.main(["--root", str(tmp_path), "--paper", str(tmp_path)]) == 0
    assert sorted(p.name for p in site.iterdir()) == ["manifest.js", "meta.js"]
    assert not (tmp_path / "data.partial").exists()
