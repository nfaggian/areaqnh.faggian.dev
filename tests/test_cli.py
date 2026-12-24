"""Tests for the areaqnh CLI subcommands (solve, verify, demo, example, serve, fetch-*)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from areaqnh import cli, examples, sources, synthetic, web
from areaqnh.labels import areas_geojson
from areaqnh.verify import Observation


def test_cli_solve_writes_geojson_and_supports_flags(tmp_path, capsys):
    fld = synthetic.field("calm")
    fld_path = tmp_path / "calm.npz"
    fld.save(fld_path)
    areas_path = tmp_path / "areas.geojson"
    areas_path.write_text(json.dumps(areas_geojson(synthetic.areas())))
    gaz_path = tmp_path / "gaz.csv"
    gaz_path.write_text("name,lat,lon\nYAAA,-34.0,141.0\n")
    out_geo = tmp_path / "sol.geojson"

    rc = cli.main([
        "solve",
        "--field", str(fld_path),
        "--areas", str(areas_path),
        "--gazetteer", str(gaz_path),
        "--window", "2026-12-22T01:00Z",
        "--geojson", str(out_geo),
        "--amd",
        "--margin", "0.5",
    ])
    assert rc == 0
    captured = capsys.readouterr()
    assert "AMD AREA QNH" in captured.out
    geo = json.loads(out_geo.read_text())
    assert geo["type"] == "FeatureCollection" and len(geo["features"]) > 0

    # Also test --no-points path.
    rc2 = cli.main([
        "solve",
        "--field", str(fld_path),
        "--areas", str(areas_path),
        "--no-points",
        "--window", "2026-12-22T01:00Z",
    ])
    assert rc2 == 0


def test_cli_solve_returns_2_on_conflicts(tmp_path, monkeypatch, capsys):
    fld = synthetic.field("calm")
    fld_path = tmp_path / "calm.npz"
    fld.save(fld_path)
    areas_path = tmp_path / "areas.geojson"
    areas_path.write_text(json.dumps(areas_geojson(synthetic.areas())))

    fake_piece = SimpleNamespace(area_id="41", period="01/04", warnings=["no straight split"])
    fake_sol = SimpleNamespace(
        ok=False,
        conflicts=["area 41 01/04: clash"],
        pieces=[fake_piece],
        messages=lambda **_kw: "AREA QNH ...",
        to_geojson=lambda: {"type": "FeatureCollection", "features": []},
    )
    monkeypatch.setattr(cli, "solve", lambda *a, **k: fake_sol)
    rc = cli.main(["solve", "--field", str(fld_path), "--areas", str(areas_path), "--window", "2026-12-22T01:00Z"])
    assert rc == 2
    err = capsys.readouterr().err
    assert "WARNING: area 41" in err
    assert "note: area 41" in err


def test_cli_demo_and_verify_round_trip(tmp_path, capsys):
    out_dir = tmp_path / "demo"
    rc = cli.main(["demo", "--out", str(out_dir), "calm"])
    assert rc == 0
    assert (out_dir / "areas.geojson").exists()
    assert (out_dir / "calm.npz").exists()
    assert (out_dir / "calm.txt").exists()
    assert (out_dir / "calm.geojson").exists()
    assert (out_dir / "calm-obs.csv").exists()
    assert (out_dir / "calm-verify.json").exists()
    capsys.readouterr()

    rc_v = cli.main([
        "verify",
        "--solution", str(out_dir / "calm.geojson"),
        "--obs", str(out_dir / "calm-obs.csv"),
    ])
    assert rc_v == 0
    report = json.loads(capsys.readouterr().out)
    assert report["overall"]["n"] > 0
    assert report["overall"]["hit_rate"] >= 0.9


def test_cli_example_unknown_and_save_field(tmp_path, monkeypatch, capsys):
    rc = cli.main(["example", "no-such-example"])
    assert rc == 1
    assert "unknown example" in capsys.readouterr().err

    saved = tmp_path / "saved"
    saved.mkdir()
    name = examples.NAMES[0]
    monkeypatch.setattr(cli, "example_report", lambda n, m, g: f"report:{n}:{m}")
    monkeypatch.setattr(examples, "field", lambda _n: synthetic.field("calm"))
    rc_ok = cli.main(["example", name, "--save-field", str(saved)])
    assert rc_ok == 0
    assert f"report:{name}:0.0" in capsys.readouterr().out
    assert (saved / f"{name}.npz").exists()


def test_cli_serve_forwards_arguments(monkeypatch):
    seen = {}

    def fake_serve(host, port, verbose=False, grid="0.25"):
        seen.update(host=host, port=port, verbose=verbose, grid=grid)

    monkeypatch.setattr(web, "serve", fake_serve)
    rc = cli.main(["serve", "--host", "0.0.0.0", "--port", "9090", "--verbose", "--grid", "0.1"])
    assert rc == 0
    assert seen == {"host": "0.0.0.0", "port": 9090, "verbose": True, "grid": "0.1"}


def test_cli_fetch_field_ecmwf_and_open_meteo(tmp_path, monkeypatch, capsys):
    fld = synthetic.field("calm")
    fld.provenance = {"source": "ecmwf", "run": "2026-12-22T00:00Z", "grid": "0.25", "failed": ["aws: timeout"]}
    monkeypatch.setattr(sources, "fetch_ecmwf_field", lambda bbox, s, e, source, grid: fld)
    monkeypatch.setattr(sources, "fetch_open_meteo_field", lambda bbox, s, e, res: fld)

    out1 = tmp_path / "ecmwf.npz"
    rc1 = cli.main([
        "fetch-field", "--provider", "ecmwf", "--bbox", "110,-45,155,-10",
        "--window", "2026-12-22T01:00Z", "--out", str(out1),
    ])
    assert rc1 == 0 and out1.exists()
    txt1 = capsys.readouterr().out
    assert "ECMWF run 2026-12-22T00:00Z" in txt1
    assert "skipped aws: timeout" in txt1

    out2 = tmp_path / "om.npz"
    rc2 = cli.main([
        "fetch-field", "--provider", "open-meteo", "--res", "1.0",
        "--window", "2026-12-22T01:00Z", "--out", str(out2),
    ])
    assert rc2 == 0 and out2.exists()
    assert sources.OPEN_METEO_ATTRIBUTION in capsys.readouterr().out


def test_cli_fetch_obs_and_check_sources(tmp_path, monkeypatch, capsys):
    class ObsList(list):
        failed = ["WA: 404"]

    obs = ObsList([Observation(np.datetime64("2026-12-22T01:00"), 145.0, -37.8, 100.0, 1013.0, "YMML")])
    monkeypatch.setattr(sources, "fetch_bom_observations", lambda states: obs)
    monkeypatch.setattr(sources, "append_observations", lambda path, items: len(items))
    rc = cli.main(["fetch-obs", "--states", "VIC", "--out", str(tmp_path / "obs.csv")])
    assert rc == 0
    out = capsys.readouterr().out
    assert "1 stations reported QNH" in out
    assert "could not fetch WA: 404" in out

    # check-sources: all OK -> 0
    monkeypatch.setattr(web, "live_windows", lambda: [np.datetime64("2026-12-22T01:00")])
    monkeypatch.setattr(
        sources, "check_ecmwf_sources",
        lambda s, e: [{"name": "ECMWF", "ok": True, "seconds": 0.4, "detail": "ready"}],
    )
    assert cli.main(["check-sources"]) == 0
    assert "1 of 1 forecast sources answered" in capsys.readouterr().out

    # check-sources: BoM failure -> 1
    monkeypatch.setattr(
        sources, "fetch_bom_observations",
        lambda _states: (_ for _ in ()).throw(RuntimeError("ftp down")),
    )
    assert cli.main(["check-sources"]) == 1
    assert "FAIL BoM observations" in capsys.readouterr().out


def test_cli_weights_error_raises_system_exit():
    with pytest.raises(SystemExit, match="--weights"):
        cli._weights(SimpleNamespace(weights="bad_key=1"))
