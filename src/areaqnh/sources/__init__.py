"""Forecast pressure and station observations from open feeds.

ECMWF IFS open data (the default forecast)
    The deterministic forecast, fetched by byte range with the
    ``ecmwf-opendata`` client: ``msl``, ``sp`` and ``2t`` only (and the
    terrain height ``z`` on the 0.1 degree grid), 3-hourly to 144 h, on a 0.25
    or 0.1 degree grid. CC BY 4.0, © ECMWF. See :mod:`.ecmwf` for the fields
    and :mod:`.ecmwf_download` for the fetching. The Bureau of Meteorology
    doesn't publish its own forecast pressure openly (ACCESS output is for
    paid Registered Users).

Open-Meteo (an alternative forecast)
    ECMWF IFS HRES through Open-Meteo's API, hourly. CC BY 4.0, free for
    non-commercial use, rate limited. See :mod:`.open_meteo`.

Bureau of Meteorology observations
    Latest station QNH from the anonymous FTP service. Its terms allow
    personal, non-commercial use and no passing on, so observations are only
    cached on this machine and never written into anything meant for
    publishing. Source: Bureau of Meteorology, © Commonwealth of Australia.
    See :mod:`.observations`.
"""

from .ecmwf import ECMWF_ATTRIBUTION, ECMWF_GRIDS, ECMWF_PARAMS, field_from_ecmwf, forecast_steps, read_grib_fields
from .ecmwf_download import (
    ECMWF_SOURCE_NAMES,
    ECMWF_SOURCES,
    check_ecmwf_sources,
    clear_old_downloads,
    fetch_ecmwf_field,
    newest_run_is_saved,
    saved_ecmwf_field,
)
from .observations import ALL_STATES, BOM_ATTRIBUTION, append_observations, fetch_bom_observations, write_observations
from .open_meteo import OPEN_METEO_ATTRIBUTION, fetch_open_meteo_field
from .shared import CACHE_DIR, bbox_of

__all__ = [
    "ALL_STATES",
    "BOM_ATTRIBUTION",
    "CACHE_DIR",
    "ECMWF_ATTRIBUTION",
    "ECMWF_GRIDS",
    "ECMWF_PARAMS",
    "ECMWF_SOURCES",
    "ECMWF_SOURCE_NAMES",
    "OPEN_METEO_ATTRIBUTION",
    "append_observations",
    "bbox_of",
    "check_ecmwf_sources",
    "clear_old_downloads",
    "fetch_bom_observations",
    "fetch_ecmwf_field",
    "fetch_open_meteo_field",
    "field_from_ecmwf",
    "forecast_steps",
    "newest_run_is_saved",
    "read_grib_fields",
    "saved_ecmwf_field",
    "write_observations",
]
