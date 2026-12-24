"""Tests of the explorer export on one model, and of the leak check.

They read the main checkout's out/ and for_paper/cache, so they skip where those are absent.
Run: python -m pytest explorer/tests -q
"""

import json
import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import export as E  # noqa: E402

ROOT = E.main_checkout()
CACHE = ROOT / "for_paper" / "cache"
pytestmark = pytest.mark.skipif(not (CACHE / "gemma-4-31B-it").exists(), reason="no for_paper/cache in this checkout")
# The external-set export and the leak check read the Models Under Pressure parquets, which a public pull lacks.
MUP = CACHE / "gemma-4-31B-it" / "ordinal" / "inference" / "models_under_pressure.parquet"
needs_mup = pytest.mark.skipif(not MUP.exists(), reason="no Models Under Pressure parquets (never shared)")


def read(path: pathlib.Path):
    body = path.read_text(encoding="utf-8")
    assert body.startswith('STAKES.put("') and body.rstrip().endswith(");")
    return json.loads(body[body.index(",") + 1 : body.rindex(")")])


@pytest.fixture()
def tmp_data(tmp_path, monkeypatch):
    monkeypatch.setattr(E, "DATA", tmp_path / "data")
    monkeypatch.setattr(E, "FIGURES", tmp_path / "figures")
    monkeypatch.setattr(E, "MODELS", [m for m in E.MODELS if m[0] == "Gemma"])
    return tmp_path / "data"


def test_geometry_of_one_model(tmp_data):
    ex = E.Export(ROOT, None)
    ex.geometry()
    g = read(tmp_data / "geometry" / "Gemma.js")
    src = pd.read_parquet(CACHE / "gemma-4-31B-it" / "bcpc" / "training.parquet")
    assert g["model"] == "Gemma"
    assert len(g["x"]) == 3 and all(len(a) == len(src) for a in g["x"])
    assert np.allclose(g["x"][0], src["BCPC1"].round(2), atol=1e-9)
    assert np.allclose(g["arc"], src["bcpc_arc_length"].round(1), atol=1e-9)
    assert np.array(g["centroids"]).shape == (7, 3)
    assert np.array(g["curve"]).shape == (100, 3)
    # the level centres are ordered along the arc for this model
    assert g["level_arc"] == sorted(g["level_arc"])
    # the curve passes near each centroid
    c, curve = np.array(g["centroids"]), np.array(g["curve"])
    gap = np.sqrt(((c[:, None] - curve[None]) ** 2).sum(-1)).min(1)
    spread = np.linalg.norm(c[-1] - c[0])
    assert (gap < 0.5 * spread).all()


def test_scores_and_prompts_of_one_model(tmp_data):
    ex = E.Export(ROOT, None)
    ex.prompts_and_scores()
    p, s = read(tmp_data / "prompts.js"), read(tmp_data / "scores.js")
    src = pd.read_parquet(CACHE / "gemma-4-31B-it" / "ordinal" / "training.parquet")
    assert p["text"] == src["text"].tolist()
    assert s["in_sample"] is True
    assert np.allclose(s["models"]["Gemma"], src["stakes_score"].round(3), atol=1e-9)
    assert [E.LEVEL_KEYS[k] for k in p["level"]] == src["stakes"].tolist()


def test_export_is_deterministic(tmp_data):
    ex = E.Export(ROOT, None)
    ex.geometry()
    first = (tmp_data / "geometry" / "Gemma.js").read_bytes()
    ex.geometry()
    assert (tmp_data / "geometry" / "Gemma.js").read_bytes() == first


@needs_mup
def test_external_sets_carry_no_text(tmp_data):
    ex = E.Export(ROOT, None)
    ex.external()
    e = read(tmp_data / "external.js")
    for k, v in e["sets"].items():
        assert set(v) == {"id", "high", "scores"}
        assert all(len(i) < 40 for i in v["id"])


@needs_mup
def test_leak_check_catches_planted_text(tmp_data):
    ex = E.Export(ROOT, None)
    ex.meta()
    assert ex.leak_check() == 0
    text = pd.read_parquet(CACHE / "gemma-4-31B-it" / "ordinal" / "inference" / "models_under_pressure.parquet")["text"]
    planted = next(t for t in text if len(t) > 120)
    ex.put("planted", {"note": "x" + planted[10:60] + "y"})
    assert ex.leak_check() > 0


def test_human_ratings_are_never_read(tmp_data):
    ex = E.Export(ROOT, None)
    with pytest.raises(RuntimeError):
        ex.src(ROOT / "out" / "human_ratings" / "anything.csv")


@needs_mup
def test_sources_and_data_name_no_local_paths(tmp_data, tmp_path):
    paper = tmp_path / "paper_figures"
    (paper / "main_plots").mkdir(parents=True)
    pdf = paper / "main_plots" / "x.pdf"
    pdf.write_bytes(b"%PDF")
    ex = E.Export(ROOT, paper)
    ex.src(pdf)
    ex.src(CACHE / "gemma-4-31B-it" / "ordinal" / "training.parquet")
    assert set(ex.sources) == {
        "paper/figures/main_plots/x.pdf",
        "for_paper/cache/gemma-4-31B-it/ordinal/training.parquet",
    }
    ex.meta()
    ex.manifest()
    assert ex.leak_check() == 0
    ex.put("planted", {"note": str(pathlib.Path.home() / "work" / "x.csv")})
    assert ex.leak_check() > 0


@pytest.mark.skipif(
    not (ROOT / "out" / "behavior" / "evals" / "rescored" / "summary.csv").exists(), reason="no behavior evals"
)
def test_behavior_evals_keep_every_row_of_the_summary(tmp_path, monkeypatch):
    monkeypatch.setattr(E, "DATA", tmp_path / "data")
    E.Export(ROOT, None).behavior_evals()
    b = read(tmp_path / "data" / "behavior_evals.js")
    src = pd.read_csv(ROOT / "out" / "behavior" / "evals" / "rescored" / "summary.csv")
    assert len(b["summary"]) == len(src)
    assert {r["model"] for r in b["summary"]} <= set(E.MAIN)
    assert np.allclose([r["estimate"] for r in b["summary"]], src["estimate"], equal_nan=True)


@pytest.mark.skipif(not (ROOT / "out" / "prefix_context" / "figure_metrics.csv").exists(), reason="no prefix context")
def test_prefix_context_covers_the_nine_models(tmp_path, monkeypatch):
    monkeypatch.setattr(E, "DATA", tmp_path / "data")
    E.Export(ROOT, None).prefix_context()
    p = read(tmp_path / "data" / "prefix_context.js")
    assert {r["model"] for r in p["metrics"]} == set(E.MAIN)
    assert {r["model"] for r in p["geometry"]} == set(E.MAIN)
    src = pd.read_csv(ROOT / "out" / "prefix_context" / "figure_metrics.csv")
    assert len(p["metrics"]) == len(src)
