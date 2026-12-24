import numpy as np
import pytest

from areaqnh import progress
from areaqnh.sources import append_observations, fetch_bom_observations
from areaqnh.sources.observations import parse_bom_observations
from areaqnh.verify import load_observations

BOM_XML = b"""<?xml version="1.0"?>
<product>
 <observations>
  <station wmo-id="94866" bom-id="086282" stn-name="MELBOURNE AIRPORT" stn-height="113.40"
           type="AWS" lat="-37.6655" lon="144.8321" description="Melbourne Airport">
   <period index="0" time-utc="2026-12-22T09:30:00+00:00" time-local="2026-12-22T20:30:00+11:00">
    <level index="0" type="surface">
     <element units="Celsius" type="air_temperature">18.4</element>
     <element units="hPa" type="pres">1012.3</element>
     <element units="hPa" type="msl_pres">1012.3</element>
     <element units="hPa" type="qnh_pres">1012.6</element>
    </level>
   </period>
  </station>
  <station wmo-id="95936" stn-name="NO QNH" stn-height="5" lat="-37.8" lon="144.9" description="No QNH">
   <period index="0" time-utc="2026-12-22T09:30:00+00:00">
    <level index="0" type="surface"><element units="hPa" type="msl_pres">1012.0</element></level>
   </period>
  </station>
 </observations>
</product>"""


def test_only_reported_qnh_is_read():
    (obs,) = parse_bom_observations(BOM_XML)
    assert obs.qnh == 1012.6
    assert obs.time == np.datetime64("2026-12-22T09:30")
    assert obs.elev_ft == pytest.approx(113.4 * 3.28084)
    assert obs.station == "94866 Melbourne Airport"


def test_repeats_are_not_added_to_the_cache_twice(tmp_path):
    observations = parse_bom_observations(BOM_XML)
    path = tmp_path / "obs.csv"
    assert append_observations(path, observations) == 1
    assert append_observations(path, observations) == 0
    assert path.read_text().count("\n") == 2


def test_an_unknown_height_stays_unknown_in_the_cache(tmp_path):
    observations = parse_bom_observations(BOM_XML.replace(b'stn-height="113.40"', b""))
    assert np.isnan(observations[0].elev_ft)
    path = tmp_path / "obs.csv"
    append_observations(path, observations)
    (saved,) = load_observations(path)
    assert np.isnan(saved.elev_ft) and saved.qnh == 1012.6


def test_each_file_is_fetched_once():
    urls = []

    def fetch(url):
        urls.append(url)
        return BOM_XML

    observations, failed = fetch_bom_observations(["vic", "NSW", "ACT"], fetch=fetch)
    assert urls == [
        "ftp://ftp.bom.gov.au/anon/gen/fwo/IDN60920.xml",
        "ftp://ftp.bom.gov.au/anon/gen/fwo/IDV60920.xml",
    ]
    assert len(observations) == 2 and failed == []


@pytest.mark.parametrize("broken", [OSError("timed out"), b"<product><cut off"])
def test_the_states_that_answer_are_kept(broken):
    def fetch(url):
        if "IDT" not in url:
            return BOM_XML
        if isinstance(broken, Exception):
            raise broken
        return broken

    events = []
    with progress.reporting(events.append):
        observations, failed = fetch_bom_observations(["VIC", "TAS"], fetch=fetch)
    assert len(observations) == 1
    assert len(failed) == 1 and failed[0].startswith("IDT60920: ")
    assert [e["text"] for e in events] == [
        "Fetching the Bureau's latest observations for TAS (1 of 2)",
        "The Bureau's file for TAS didn't come through.",
        "Fetching the Bureau's latest observations for VIC (2 of 2)",
    ]
    with pytest.raises(RuntimeError, match="could not fetch BoM"):
        fetch_bom_observations(["TAS"], fetch=fetch)
