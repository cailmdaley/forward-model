"""Exposure telemetry and site seeing metadata fetchers and loaders for `narcissus.surveys`.

Provides reusable fetchers and offline loaders for CFHT/MegaCam CADC primary-header
keywords, CADC CAOM2 TAP exposure tables, and Maunakea Weather Center (MKAM) DIMM/MASS
seeing time series. Metadata attach directly onto `narcissus.contracts.ExposureTable`
instances so downstream `SurveyConditions` consumers can condition PSF and systematics
models on per-exposure observing state.

Not differentiable: these are I/O and table-joining utilities.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import csv
from dataclasses import dataclass
import datetime as dt
from pathlib import Path
import ssl
import time
import urllib.parse
import urllib.request

import numpy as np
import pyarrow as pa

from narcissus.contracts import ExposureTable

__all__ = [
    "CADC_PRIMARY_HEADER_KEYS",
    "MaunakeaSeeing",
    "attach_site_metadata",
    "fetch_cadc_headers",
    "fetch_cadc_tap_metadata",
    "fetch_maunakea_seeing",
    "load_cadc_headers",
    "load_cadc_tap_metadata",
    "load_maunakea_seeing",
    "parse_fits_primary_header",
    "ut_nights_from_mjd",
]

CADC_PRIMARY_HEADER_KEYS: tuple[str, ...] = (
    "EXPNUM",
    "MJD-OBS",
    "EXPTIME",
    "AIRMASS",
    "TELALT",
    "DOMEAZ",
    "ROTANGLE",
    "TELFOCUS",
    "CALFOCUS",
    "DEFOCUS",
    "WINDSCR",
    "DOMELOUV",
    "VENTMODE",
    "DOMESHUT",
    "TESPMIRE",
    "TESPMIRW",
    "TESPMIRS",
    "TEAPMCLW",
    "TEAMIRCO",
    "TEATRNGE",
    "TEATRNGW",
    "TESTSPHE",
    "TESTTRSH",
    "TESTTRNM",
    "TESTTREM",
    "TESTTRWM",
    "TESTTRSL",
    "TESTTRSE",
    "TEALOWWS",
    "TEATOPWS",
    "TEA2INCH",
    "TEA6FOOT",
    "TEAWTHRT",
    "TEMPERAT",
    "WINDSPED",
    "WINDDIR",
    "RELHUMID",
    "PRESSURE",
    "ISUSTDVX",
    "ISUSTDVY",
    "TCSSEHA",
    "TCSSEDEC",
    "TCSGEHA",
    "TCSGEDEC",
    "DETTEM",
    "DDSEEMED",
    "WDSEEMED",
    "WMSEEMED",
    "SPOZPMED",
)

_CADC_RAVEN_TEMPLATE = (
    "https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/raven/files/cadc:CFHT/{exp_id}o.fits.fz"
)
_CADC_TAP_URL = "https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/argus/sync"
_MKWC_URL_TEMPLATE = "http://mkwc.ifa.hawaii.edu/current/seeing/{inst}/{day:%Y%m%d}.{inst}.dat"
_MJD_EPOCH = dt.datetime(1858, 11, 17)
_HST_OFFSET_DAYS = 10.0 / 24.0
_SENTINEL_MISSING = -9999.0


def parse_fits_primary_header(
    raw_header: str,
    *,
    keys: Sequence[str] = CADC_PRIMARY_HEADER_KEYS,
) -> dict[str, str]:
    """Parse selected keyword values from an ASCII 80-byte-card FITS primary header.

    Parameters
    ----------
    raw_header : str
        Raw ASCII bytes decoded from the start of a FITS file (typically the first
        34,560 bytes fetched via an HTTP Range request).
    keys : Sequence[str], optional
        Header keywords to extract. Defaults to `CADC_PRIMARY_HEADER_KEYS`.

    Returns
    -------
    dict[str, str]
        Mapping of found keyword names to stripped string values.
    """
    wanted = set(keys)
    record: dict[str, str] = {}
    for offset in range(0, len(raw_header), 80):
        card = raw_header[offset : offset + 80]
        if card.startswith("END") and card[3:].strip() == "":
            break
        key = card[:8].strip()
        if key in wanted and card[8:10] == "= ":
            value = card[10:].split("/", 1)[0].strip().strip("'").strip()
            record[key] = value
    return record


def fetch_cadc_headers(
    exp_ids: Sequence[str | int],
    output_csv: str | Path,
    *,
    cert_path: str | Path,
    keys: Sequence[str] = CADC_PRIMARY_HEADER_KEYS,
    url_template: str = _CADC_RAVEN_TEMPLATE,
    range_bytes: int = 34560,
    retries: int = 3,
    sleep_s: float = 0.3,
    timeout_s: float = 60.0,
    max_consecutive_failures: int = 20,
) -> Path:
    """Fetch FITS primary-header keywords from CADC via resumable HTTP Range requests.

    Only the first `range_bytes` bytes of each exposure file are downloaded. Existing
    exposure IDs already present in `output_csv` are skipped so interrupted runs resume
    cleanly.

    Parameters
    ----------
    exp_ids : Sequence[str | int]
        Exposure identifiers (e.g. CFHT `EXPNUM` values).
    output_csv : str or Path
        Destination CSV file path.
    cert_path : str or Path
        Path to a valid CADC X.509 client proxy certificate (e.g. `~/.ssl/cadcproxy.pem`).
    keys : Sequence[str], optional
        FITS header keywords to extract.
    url_template : str, optional
        URL format string accepting `{exp_id}`.
    range_bytes : int, optional
        Number of leading bytes to request per file.
    retries : int, optional
        Number of attempts per exposure before recording an error status.
    sleep_s : float, optional
        Delay in seconds between requests for rate limiting.
    timeout_s : float, optional
        Per-request socket timeout in seconds.
    max_consecutive_failures : int, optional
        Abort early if this many consecutive exposures fail.

    Returns
    -------
    Path
        Path to the written CSV file.
    """
    out_path = Path(output_csv)
    cert = Path(cert_path).expanduser()
    if not cert.is_file():
        raise FileNotFoundError(f"CADC client certificate not found: {cert}")

    done: set[str] = set()
    if out_path.exists():
        with out_path.open("r", newline="") as fh:
            done = {row["id"] for row in csv.DictReader(fh) if "id" in row}

    ctx = ssl.create_default_context()
    ctx.load_cert_chain(str(cert))
    opener = urllib.request.build_opener(urllib.request.HTTPSHandler(context=ctx))

    key_list = list(keys)
    todo = [str(eid) for eid in exp_ids if str(eid) not in done]
    write_header = not out_path.exists() or not done
    out_path.parent.mkdir(parents=True, exist_ok=True)

    consecutive_failures = 0
    with out_path.open("a", newline="") as fh:
        writer = csv.writer(fh)
        if write_header:
            writer.writerow(["id", "status", *key_list])
        for i, eid in enumerate(todo):
            url = url_template.format(exp_id=eid)
            raw: str | None = None
            status = "ok"
            for attempt in range(retries):
                try:
                    req = urllib.request.Request(
                        url, headers={"Range": f"bytes=0-{range_bytes - 1}"}
                    )
                    raw = opener.open(req, timeout=timeout_s).read().decode("ascii", "replace")
                    break
                except Exception as exc:
                    raw = None
                    code = getattr(exc, "code", "")
                    status = f"err:{type(exc).__name__}:{code}"
                    time.sleep(5.0 * (attempt + 1))

            rec: dict[str, str] = {}
            if raw is not None:
                rec = parse_fits_primary_header(raw, keys=key_list)
                if "EXPNUM" in key_list and "EXPNUM" not in rec:
                    status = "noheader"

            consecutive_failures = consecutive_failures + 1 if status != "ok" else 0
            writer.writerow([eid, status, *(rec.get(k, "") for k in key_list)])
            if i % 50 == 0:
                fh.flush()
            if consecutive_failures >= max_consecutive_failures:
                break
            if sleep_s > 0:
                time.sleep(sleep_s)

    return out_path


def fetch_cadc_tap_metadata(
    exp_ids: Sequence[str | int],
    output_csv: str | Path,
    *,
    collection: str = "CFHT",
    product_like: str = "%p",
    batch_size: int = 400,
    sleep_s: float = 1.0,
    timeout_s: float = 300.0,
    tap_url: str = _CADC_TAP_URL,
) -> Path:
    """Fetch per-exposure metadata from CADC's public CAOM2 TAP service.

    Parameters
    ----------
    exp_ids : Sequence[str | int]
        Observation IDs to query in batches.
    output_csv : str or Path
        Destination CSV file path.
    collection : str, optional
        CAOM2 collection name (default `"CFHT"`).
    product_like : str, optional
        SQL `LIKE` pattern for `p.productID` (default `"%p"` for Elixir-processed exposures).
    batch_size : int, optional
        Number of observation IDs per ADQL query.
    sleep_s : float, optional
        Delay in seconds between batches.
    timeout_s : float, optional
        HTTP request timeout in seconds.
    tap_url : str, optional
        Synchronous TAP endpoint URL.

    Returns
    -------
    Path
        Path to the written CSV file.
    """
    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    id_strs = [str(eid) for eid in exp_ids]

    first = True
    with out_path.open("w", newline="") as fh:
        for start in range(0, len(id_strs), batch_size):
            batch = id_strs[start : start + batch_size]
            ids_sql = ",".join(f"'{eid}'" for eid in batch)
            query = (
                "SELECT o.observationID, p.time_bounds_lower, p.time_exposure, "
                "o.environment_elevation, o.environment_ambientTemp, "
                "o.environment_humidity, p.energy_bandpassName "
                "FROM caom2.Observation o JOIN caom2.Plane p ON o.obsID=p.obsID "
                f"WHERE o.collection='{collection}' AND p.productID LIKE '{product_like}' "
                f"AND o.observationID IN ({ids_sql})"
            )
            payload = urllib.parse.urlencode(
                {"LANG": "ADQL", "FORMAT": "csv", "QUERY": query}
            ).encode("utf-8")
            text = urllib.request.urlopen(tap_url, payload, timeout=timeout_s).read().decode(
                "utf-8"
            )
            lines = text.splitlines()
            if not lines:
                continue
            fh.write("\n".join(lines if first else lines[1:]) + "\n")
            first = False
            if sleep_s > 0:
                time.sleep(sleep_s)

    return out_path


def ut_nights_from_mjd(mjd: np.ndarray | Sequence[float]) -> list[dt.date]:
    """Map UTC MJD timestamps to sorted Maunakea UT morning night dates.

    MKAM seeing files are named by the UT date of local morning (`HST = UT - 10 h`),
    so shifting by `-10 h + 12 h` maps every timestamp in a Hawaiian night to a single
    calendar date.
    """
    arr = np.asarray(mjd, dtype=np.float64)
    valid = arr[np.isfinite(arr)]
    nights = {
        (_MJD_EPOCH + dt.timedelta(days=float(m) - _HST_OFFSET_DAYS + 0.5)).date()
        for m in valid
    }
    return sorted(nights)


def _hst_ymdhms_to_mjd_utc(
    year: int, month: int, day: int, hour: int, minute: int, second: int
) -> float:
    """Convert an HST `(Y, M, D, h, m, s)` timestamp to UTC MJD."""
    delta = dt.datetime(year, month, day, hour, minute, second) - _MJD_EPOCH
    return delta.total_seconds() / 86400.0 + _HST_OFFSET_DAYS


def fetch_maunakea_seeing(
    mjd: np.ndarray | Sequence[float],
    output_npz: str | Path,
    *,
    sleep_s: float = 0.5,
    timeout_s: float = 60.0,
    url_template: str = _MKWC_URL_TEMPLATE,
) -> Path:
    """Download Maunakea MKAM DIMM and MASS zenith seeing (500 nm) for observing nights.

    Parameters
    ----------
    mjd : array_like
        Exposure UTC MJD timestamps defining the nights to fetch.
    output_npz : str or Path
        Destination `.npz` path containing `nights`, `t_dimm`, `s_dimm`, `t_mass`, `s_mass`.
    sleep_s : float, optional
        Delay in seconds between requests.
    timeout_s : float, optional
        HTTP timeout in seconds.
    url_template : str, optional
        URL format string accepting `{inst}` (`"dimm"` or `"mass"`) and `{day}`.

    Returns
    -------
    Path
        Path to the saved `.npz` file.
    """
    out_path = Path(output_npz)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nights = ut_nights_from_mjd(mjd)
    series: dict[str, list[float]] = {k: [] for k in ("t_dimm", "s_dimm", "t_mass", "s_mass")}

    for day in nights:
        for inst in ("dimm", "mass"):
            url = url_template.format(inst=inst, day=day)
            try:
                text = urllib.request.urlopen(url, timeout=timeout_s).read().decode("utf-8")
            except Exception:
                continue
            for line in text.splitlines():
                parts = line.split()
                if len(parts) < 7:
                    continue
                try:
                    t_mjd = _hst_ymdhms_to_mjd_utc(*(int(p) for p in parts[:6]))
                    seeing = float(parts[6])
                except ValueError:
                    continue
                series[f"t_{inst}"].append(t_mjd)
                series[f"s_{inst}"].append(seeing)
            if sleep_s > 0:
                time.sleep(sleep_s)

    np.savez(
        out_path,
        nights=np.array([str(d) for d in nights]),
        **{k: np.asarray(v, dtype=np.float64) for k, v in series.items()},
    )
    return out_path


@dataclass(frozen=True)
class MaunakeaSeeing:
    """Time series of Maunakea MKAM DIMM (total) and MASS (free-atmosphere) seeing.

    All seeing values are zenith FWHM in arcseconds at 500 nm; timestamps are UTC MJD.
    """

    nights: np.ndarray
    t_dimm: np.ndarray
    s_dimm: np.ndarray
    t_mass: np.ndarray
    s_mass: np.ndarray

    def seeing_at(
        self,
        mjd: float | np.ndarray,
        *,
        window_minutes: float = 10.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return median `(dimm_arcsec, mass_arcsec)` within `±window_minutes` of `mjd`.

        Entries with no monitor readings in the window are `np.nan`.
        """
        t_query = np.atleast_1d(np.asarray(mjd, dtype=np.float64))
        half_win = float(window_minutes) / 1440.0
        dimm = _windowed_median(self.t_dimm, self.s_dimm, t_query, half_win)
        mass = _windowed_median(self.t_mass, self.s_mass, t_query, half_win)
        return dimm, mass


def _windowed_median(
    t_series: np.ndarray,
    values: np.ndarray,
    t_query: np.ndarray,
    half_window_days: float,
) -> np.ndarray:
    """Fast sorted-search windowed median for 1D time series."""
    out = np.full(t_query.shape, np.nan, dtype=np.float64)
    if t_series.size == 0 or t_query.size == 0:
        return out
    order = np.argsort(t_series)
    ts = t_series[order]
    vs = values[order]
    lo = np.searchsorted(ts, t_query - half_window_days, side="left")
    hi = np.searchsorted(ts, t_query + half_window_days, side="right")
    for idx, (a, b) in enumerate(zip(lo, hi)):
        if b > a:
            seg = vs[a:b]
            good = seg[np.isfinite(seg) & (seg > 0.0)]
            if good.size > 0:
                out[idx] = float(np.median(good))
    return out


def load_maunakea_seeing(path: str | Path) -> MaunakeaSeeing:
    """Load a Maunakea DIMM/MASS `.npz` archive created by `fetch_maunakea_seeing`."""
    with np.load(Path(path)) as data:
        return MaunakeaSeeing(
            nights=np.asarray(data["nights"]),
            t_dimm=np.asarray(data["t_dimm"], dtype=np.float64),
            s_dimm=np.asarray(data["s_dimm"], dtype=np.float64),
            t_mass=np.asarray(data["t_mass"], dtype=np.float64),
            s_mass=np.asarray(data["s_mass"], dtype=np.float64),
        )


def _parse_float_or_nan(raw: str, *, mask_sentinels: bool = True) -> float:
    text = raw.strip()
    if not text:
        return float("nan")
    try:
        val = float(text)
    except ValueError:
        return float("nan")
    if mask_sentinels and val <= _SENTINEL_MISSING:
        return float("nan")
    return val


def load_cadc_headers(
    path: str | Path,
    *,
    mask_sentinels: bool = True,
) -> dict[str, np.ndarray]:
    """Load a CADC primary-header CSV table into typed 1D NumPy arrays.

    String-valued dome/vent flags remain string arrays; numeric keywords are parsed as
    `float64` (with `EXPNUM` as `int64`) and `-9999.90` sentinel values mapped to `NaN`
    when `mask_sentinels=True`.
    """
    string_cols = {"id", "status", "DOMELOUV", "VENTMODE", "DOMESHUT"}
    with Path(path).open("r", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        return {}

    cols: dict[str, np.ndarray] = {}
    for name in rows[0].keys():
        if name == "EXPNUM":
            vals = []
            for r in rows:
                s = r.get(name, "").strip()
                vals.append(int(float(s)) if s else -1)
            cols["exp_id"] = np.asarray(vals, dtype=np.int64)
        elif name in string_cols:
            cols[name] = np.asarray([r.get(name, "").strip() for r in rows])
        else:
            cols[name] = np.asarray(
                [_parse_float_or_nan(r.get(name, ""), mask_sentinels=mask_sentinels) for r in rows],
                dtype=np.float64,
            )
    return cols


def load_cadc_tap_metadata(path: str | Path) -> dict[str, np.ndarray]:
    """Load a CADC CAOM2 TAP CSV table into typed 1D NumPy arrays."""
    with Path(path).open("r", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        return {}

    return {
        "exp_id": np.asarray([int(float(r["observationID"])) for r in rows], dtype=np.int64),
        "mjd_start": np.asarray(
            [_parse_float_or_nan(r.get("time_bounds_lower", "")) for r in rows], dtype=np.float64
        ),
        "exptime": np.asarray(
            [_parse_float_or_nan(r.get("time_exposure", "")) for r in rows], dtype=np.float64
        ),
        "elevation_deg": np.asarray(
            [_parse_float_or_nan(r.get("environment_elevation", "")) for r in rows],
            dtype=np.float64,
        ),
        "ambient_temp_c": np.asarray(
            [_parse_float_or_nan(r.get("environment_ambientTemp", "")) for r in rows],
            dtype=np.float64,
        ),
        "humidity_pct": np.asarray(
            [_parse_float_or_nan(r.get("environment_humidity", "")) for r in rows],
            dtype=np.float64,
        ),
        "bandpass_name": np.asarray([r.get("energy_bandpassName", "").strip() for r in rows]),
    }


def attach_site_metadata(
    exposures: ExposureTable,
    *,
    cadc_headers: Mapping[str, np.ndarray] | None = None,
    cadc_tap: Mapping[str, np.ndarray] | None = None,
    seeing: MaunakeaSeeing | None = None,
    header_columns: Sequence[str] = (
        "TELALT",
        "DOMEAZ",
        "TEMPERAT",
        "PRESSURE",
        "WINDSPED",
        "WINDDIR",
        "RELHUMID",
        "DEFOCUS",
    ),
    window_minutes: float = 10.0,
) -> ExposureTable:
    """Attach site seeing and CADC telemetry columns onto an `ExposureTable`.

    Joins by `exp_id` for CADC tables and interpolates MKAM DIMM/MASS seeing at each
    exposure's `mjd` timestamp. Preserves all existing columns and `ExposureMetadata`.

    Parameters
    ----------
    exposures : ExposureTable
        Input single-exposure metadata table.
    cadc_headers : Mapping[str, np.ndarray], optional
        Output of `load_cadc_headers`.
    cadc_tap : Mapping[str, np.ndarray], optional
        Output of `load_cadc_tap_metadata`.
    seeing : MaunakeaSeeing, optional
        Output of `load_maunakea_seeing`.
    header_columns : Sequence[str], optional
        Subset of CADC header keywords to attach (lowercase prefixed with `hdr_`).
    window_minutes : float, optional
        Half-window in minutes for median DIMM/MASS seeing lookup.

    Returns
    -------
    ExposureTable
        New `ExposureTable` with attached site/telemetry columns.
    """
    table = exposures.table
    exp_ids = exposures["exp_id"]
    n_rows = len(exposures)

    def _set_col(tbl: pa.Table, name: str, arr: np.ndarray) -> pa.Table:
        pa_arr = pa.array(arr)
        if name in tbl.column_names:
            idx = tbl.column_names.index(name)
            return tbl.set_column(idx, name, pa_arr)
        return tbl.append_column(name, pa_arr)

    if seeing is not None:
        dimm, mass = seeing.seeing_at(exposures["mjd"], window_minutes=window_minutes)
        table = _set_col(table, "dimm_seeing_arcsec", dimm.astype(np.float32))
        table = _set_col(table, "mass_seeing_arcsec", mass.astype(np.float32))

    if cadc_headers is not None and "exp_id" in cadc_headers:
        lookup = {int(eid): idx for idx, eid in enumerate(cadc_headers["exp_id"])}
        indices = np.array([lookup.get(int(eid), -1) for eid in exp_ids], dtype=np.int64)
        found = indices >= 0
        for key in header_columns:
            if key not in cadc_headers:
                continue
            src = cadc_headers[key]
            col_name = f"hdr_{key.lower()}"
            if np.issubdtype(src.dtype, np.number):
                vals = np.full(n_rows, np.nan, dtype=np.float32)
                vals[found] = src[indices[found]].astype(np.float32)
            else:
                vals = np.full(n_rows, "", dtype=object)
                vals[found] = src[indices[found]]
                vals = np.asarray(vals, dtype=str)
            table = _set_col(table, col_name, vals)

    if cadc_tap is not None and "exp_id" in cadc_tap:
        lookup = {int(eid): idx for idx, eid in enumerate(cadc_tap["exp_id"])}
        indices = np.array([lookup.get(int(eid), -1) for eid in exp_ids], dtype=np.int64)
        found = indices >= 0
        for key in ("elevation_deg", "ambient_temp_c", "humidity_pct"):
            if key not in cadc_tap:
                continue
            vals = np.full(n_rows, np.nan, dtype=np.float32)
            vals[found] = cadc_tap[key][indices[found]].astype(np.float32)
            table = _set_col(table, f"site_{key}", vals)

    return ExposureTable(table=table, metadata=exposures.metadata)
