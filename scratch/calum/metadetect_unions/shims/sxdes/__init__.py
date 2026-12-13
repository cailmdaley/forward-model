"""Stand-in for sxdes.run_sep (DES's sep wrapper), built on photutils because sep has no wheel on nibi.

Same algorithm and the same defaults as sxdes / metadetect's test config: convolve with a normalised 7x7 Gaussian
(FWHM 3 px), threshold at DETECT_THRESH x the unfiltered pixel noise, at least ``minarea`` connected pixels
(8-connectivity), then SExtractor-style multi-threshold deblending (``deblend_nthresh`` exponential levels,
``deblend_cont`` minimum contrast).  Centroids are isophotal barycentres of the unfiltered image, as sep's x, y.

Known differences from sep: no cleaning pass; flux_radius is the Gaussian half-light radius 1.1774 sqrt(a b) from
the isophotal second moments rather than sep's curve of growth (metadetect uses it only for box sizes, and the
UNIONS config fixes the box); flags are 0.
"""
import numpy as np
from scipy.ndimage import convolve

DETECT_THRESH = 0.8
KERNEL = [
    [0.004963, 0.021388, 0.051328, 0.068707, 0.051328, 0.021388, 0.004963],
    [0.021388, 0.092163, 0.221178, 0.296069, 0.221178, 0.092163, 0.021388],
    [0.051328, 0.221178, 0.530797, 0.710525, 0.530797, 0.221178, 0.051328],
    [0.068707, 0.296069, 0.710525, 0.951108, 0.710525, 0.296069, 0.068707],
    [0.051328, 0.221178, 0.530797, 0.710525, 0.530797, 0.221178, 0.051328],
    [0.021388, 0.092163, 0.221178, 0.296069, 0.221178, 0.092163, 0.021388],
    [0.004963, 0.021388, 0.051328, 0.068707, 0.051328, 0.021388, 0.004963],
]
SX_CONFIG = {"deblend_cont": 0.00001, "deblend_nthresh": 64, "minarea": 4, "filter_type": "conv",
             "filter_kernel": np.array(KERNEL)}

DTYPE = [("number", "i4"), ("x", "f8"), ("y", "f8"), ("a", "f4"), ("b", "f4"), ("theta", "f4"), ("flux", "f4"),
         ("npix", "i4"), ("xmin", "i4"), ("xmax", "i4"), ("ymin", "i4"), ("ymax", "i4"), ("flux_radius", "f4"),
         ("iso_radius", "f4"), ("flags", "i2")]


def run_sep(image, noise, mask=None, config=None, thresh=None):
    from photutils.segmentation import SourceCatalog, deblend_sources, detect_sources

    cfg = dict(SX_CONFIG)
    if config:
        cfg.update(config)
    thresh = DETECT_THRESH if thresh is None else thresh
    k = np.asarray(cfg["filter_kernel"], float)
    k = k / k.sum()
    img = np.asarray(image, float)
    if mask is not None:
        img = np.where(mask, 0.0, img)
    conv = convolve(img, k, mode="constant")
    seg_img = np.zeros(img.shape, np.int32)
    seg = detect_sources(conv, thresh * noise, npixels=cfg["minarea"], mask=mask, connectivity=8)
    if seg is None:
        return np.zeros(0, DTYPE), seg_img
    seg = deblend_sources(conv, seg, npixels=cfg["minarea"], nlevels=int(cfg["deblend_nthresh"]),
                          contrast=cfg["deblend_cont"], mode="exponential", connectivity=8, progress_bar=False)
    seg.relabel_consecutive()
    cat = SourceCatalog(img, seg)
    x, y = np.asarray(cat.xcentroid, float), np.asarray(cat.ycentroid, float)
    ok = np.isfinite(x) & np.isfinite(y)
    out = np.zeros(int(ok.sum()), DTYPE)
    lab = np.asarray(cat.labels)[ok]
    out["number"], out["x"], out["y"] = lab, x[ok], y[ok]
    a = np.asarray(cat.semimajor_sigma.value, float)[ok]
    b = np.asarray(cat.semiminor_sigma.value, float)[ok]
    out["a"], out["b"] = a, b
    out["theta"] = np.radians(np.asarray(cat.orientation.value, float)[ok])
    out["flux"] = np.asarray(cat.segment_flux, float)[ok]
    area = np.asarray(cat.area.value, float)[ok]
    out["npix"] = area
    out["xmin"], out["xmax"] = np.asarray(cat.bbox_xmin)[ok], np.asarray(cat.bbox_xmax)[ok]
    out["ymin"], out["ymax"] = np.asarray(cat.bbox_ymin)[ok], np.asarray(cat.bbox_ymax)[ok]
    out["flux_radius"] = 1.1774 * np.sqrt(np.clip(a * b, 0, None))
    out["iso_radius"] = np.sqrt(area / np.pi)
    if not ok.all():                      # drop labels without a centroid from the seg map too
        seg_img = np.where(np.isin(seg.data, lab), seg.data, 0).astype(np.int32)
    else:
        seg_img = seg.data.astype(np.int32)
    return out, seg_img
