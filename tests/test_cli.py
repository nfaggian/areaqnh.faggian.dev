import json
from types import SimpleNamespace

import numpy as np
import pytest

from areaqnh import cli, examples, sources, synthetic, web
from areaqnh.labels import areas_geojson
from areaqnh.verify import Observation


@pytest.fixture()
def calm_field(tmp_path):
    path = tmp_path / "calm.npz"
    synthetic.field("calm").save(path)
    return str(path)


def _solve(field, *options):
    return cli.main(["solve", "--field", field, "--window", "2026-12-22T01:00Z", *options])


def test_solve_takes_areas_and_points_of_your_own(calm_field, tmp_path, capsys):
    areas = tmp_path / "areas.geojson"
    areas.write_text(json.dumps(areas_geojson(synthetic.areas()[:3])))
    gazetteer = tmp_path / "gaz.csv"
    gazetteer.write_text("name,lat,lon\nYAAA,-34.0,141.0\n")
    out = tmp_path / "sol.geojson"
    options = ["--areas", str(areas), "--gazetteer", str(gazetteer), "--geojson", str(out), "--margin", "0.5"]
    assert _solve(calm_field, *options, "--amd") == 0
    message = capsys.readouterr().out
    assert message.startswith("AMD AREA QNH 01/04") and message.count("AREA 2") == 3
    assert {f["properties"]["area_id"] for f in json.loads(out.read_text())["features"]} == {"20", "21", "22"}


def test_solve_without_points_writes_coordinates(tmp_path, capsys):
    path = tmp_path / "front.npz"
    synthetic.field("front").save(path)
    assert _solve(str(path), "--no-points") == 0
    message = capsys.readouterr().out
    assert " OF " in message and "/Y" not in message


def test_solve_exits_with_2_on_a_conflict(calm_field, monkeypatch, capsys):
    solution = SimpleNamespace(
        ok=False,
        conflicts=["area 41 01/04: clash"],
        pieces=[SimpleNamespace(area_id="41", period="01/04", warnings=["no straight split"])],
        messages=lambda **_kw: "AREA QNH ...",
    )
    monkeypatch.setattr(cli, "solve", lambda *_args, **_kwargs: solution)
    assert _solve(calm_field) == 2
    assert capsys.readouterr().err == "WARNING: area 41 01/04: clash\nnote: area 41 01/04: no straight split\n"


def test_solve_takes_weights(calm_field):
    assert _solve(calm_field, "--weights", "mae=2") == 0
    with pytest.raises(SystemExit, match="--weights: unknown split weight 'nope'"):
        _solve(calm_field, "--weights", "nope=1")


@pytest.mark.parametrize("margin", ["-1", "5", "nan"])
def test_a_margin_cannot_loosen_or_use_up_the_tolerance(margin, capsys):
    with pytest.raises(SystemExit):
        cli.main(["example", f"--margin={margin}"])
    assert "must be at least 0 and below 5 hPa" in capsys.readouterr().err


def test_demo_writes_files_that_verify_reads(tmp_path, capsys):
    assert cli.main(["demo", "--out", str(tmp_path), "calm"]) == 0
    assert {p.name for p in tmp_path.iterdir()} == {
        "areas.geojson", "calm.npz", "calm.txt", "calm.geojson", "calm-obs.csv", "calm-verify.json",
    }
    capsys.readouterr()
    files = ["--solution", str(tmp_path / "calm.geojson"), "--obs", str(tmp_path / "calm-obs.csv")]
    assert cli.main(["verify", *files]) == 0
    overall = json.loads(capsys.readouterr().out)["overall"]
    assert overall["n"] > 0 and overall["hit_rate"] >= 0.9


def test_example_reports_each_window_and_saves_the_field(tmp_path, capsys):
    name = "troughs-dec-2025"
    assert cli.main(["example", name, "--save-field", str(tmp_path)]) == 0
    text = capsys.readouterr().out
    assert examples.EXAMPLES[name].title in text
    assert "AREA QNH 04/07" in text and "AREA QNH 07/10" in text
    assert "within ±5 hPa" in text
    assert (tmp_path / f"{name}.npz").exists()


def test_example_refuses_an_unknown_name(capsys):
    assert cli.main(["example", "nope"]) == 1
    assert "unknown example 'nope'" in capsys.readouterr().err


def test_serve_passes_its_options_on(monkeypatch):
    seen = {}
    monkeypatch.setattr(web, "serve", lambda host, port, **options: seen.update(host=host, port=port, **options))
    assert cli.main(["serve", "--host", "0.0.0.0", "--port", "9090", "--verbose", "--grid", "0.1"]) == 0
    assert seen == {"host": "0.0.0.0", "port": 9090, "verbose": True, "grid": "0.1"}


def test_fetch_field_from_either_provider(tmp_path, monkeypatch, capsys):
    fld = synthetic.field("calm")
    fld.provenance = {"source": "aws", "run": "2026-12-22T00Z", "grid": "0.25", "failed": ["google: timeout"]}
    monkeypatch.setattr(sources, "fetch_ecmwf_field", lambda bbox, start, end, source, grid: fld)
    monkeypatch.setattr(sources, "fetch_open_meteo_field", lambda bbox, start, end, res: fld)
    out = tmp_path / "field.npz"
    fetch = ["fetch-field", "--window", "2026-12-22T01:00Z", "--out", str(out)]
    assert cli.main([*fetch, "--bbox", "110,-45,155,-10"]) == 0
    text = capsys.readouterr().out
    assert "ECMWF run 2026-12-22T00Z (0.25° grid) from ECMWF's copy on Amazon Web Services" in text
    assert "skipped google: timeout" in text and sources.ECMWF_ATTRIBUTION in text
    assert out.exists()
    assert cli.main([*fetch, "--provider", "open-meteo", "--res", "1.0"]) == 0
    text = capsys.readouterr().out
    assert sources.OPEN_METEO_ATTRIBUTION in text and "saved on this machine" not in text
    fld.provenance = {"source": "cache", "fetched": "2026-12-21T23:10Z", "path": "/cache/om.npz"}
    assert cli.main([*fetch, "--provider", "open-meteo"]) == 0
    text = capsys.readouterr().out
    assert "saved on this machine at 2026-12-21T23:10Z" in text and "delete /cache/om.npz" in text


OBSERVATION = Observation(np.datetime64("2026-12-22T01:00"), 145.0, -37.8, 100.0, 1013.0, "YMML")


def test_fetch_obs_adds_to_the_cache(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sources, "fetch_bom_observations", lambda states: ([OBSERVATION], ["WA: 404"]))
    path = tmp_path / "obs.csv"
    assert cli.main(["fetch-obs", "--states", "VIC,WA", "--out", str(path)]) == 0
    text = capsys.readouterr().out
    assert f"1 stations reported QNH; 1 new rows in {path}" in text
    assert "could not fetch WA: 404" in text and sources.BOM_ATTRIBUTION in text


def test_check_sources_fails_when_the_observations_do(monkeypatch, capsys):
    row = {"name": "ECMWF", "ok": True, "seconds": 0.4, "detail": "ready"}
    monkeypatch.setattr(sources, "check_ecmwf_sources", lambda start, end: [row])
    monkeypatch.setattr(sources, "fetch_bom_observations", lambda states: ([OBSERVATION], []))
    assert cli.main(["check-sources"]) == 0
    assert "1 of 1 forecast sources answered" in capsys.readouterr().out

    def down(_states):
        raise RuntimeError("ftp down")

    monkeypatch.setattr(sources, "fetch_bom_observations", down)
    assert cli.main(["check-sources"]) == 1
    assert "FAIL BoM observations" in capsys.readouterr().out
