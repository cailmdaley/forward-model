"""Survey-specific geometry, observing conditions, and parent-population loaders."""

from . import site_metadata, unions_conditions, unions_sky
from .site_metadata import (
    CADC_PRIMARY_HEADER_KEYS,
    CFIS_PROGRAMMES,
    MaunakeaSeeing,
    attach_site_metadata,
    cadc_exposure_table,
    fetch_cadc_exposure_ids,
    fetch_cadc_headers,
    fetch_cadc_tap_metadata,
    fetch_maunakea_seeing,
    fetch_megacam_ccd_headers,
    load_cadc_exposure_ids,
    load_cadc_headers,
    load_cadc_tap_metadata,
    load_maunakea_seeing,
    megacam_focal_plane,
    parse_fits_primary_header,
    ut_nights_from_mjd,
)
from .unions_conditions import (
    PsfExField,
    PsfExModel,
    UnionsTileConditions,
    build_exposure_table,
    load_tile_conditions,
)
from .unions_sky import (
    load_unions_maps_npz,
    load_unions_sky_parquet,
)

__all__ = [
    "CADC_PRIMARY_HEADER_KEYS",
    "CFIS_PROGRAMMES",
    "MaunakeaSeeing",
    "PsfExField",
    "PsfExModel",
    "UnionsTileConditions",
    "attach_site_metadata",
    "build_exposure_table",
    "cadc_exposure_table",
    "fetch_cadc_exposure_ids",
    "fetch_cadc_headers",
    "fetch_cadc_tap_metadata",
    "fetch_maunakea_seeing",
    "fetch_megacam_ccd_headers",
    "load_cadc_exposure_ids",
    "load_cadc_headers",
    "load_cadc_tap_metadata",
    "load_maunakea_seeing",
    "megacam_focal_plane",
    "load_tile_conditions",
    "load_unions_maps_npz",
    "load_unions_sky_parquet",
    "parse_fits_primary_header",
    "site_metadata",
    "unions_conditions",
    "unions_sky",
    "ut_nights_from_mjd",
]
