"""Minimal stand-in for the meds package (no wheel on nibi).

metadetect wraps each cell in a MEDS-like interface (metadetect.detect.MEDSInterface -> ngmix NGMixMEDS ->
meds.MEDS). That subclass supplies get_cutout, get_psf and the catalogue; from the base class it needs only the
catalogue-driven pieces below. uberseg follows meds.MEDS.get_uberseg: a pixel keeps its weight if the nearest
segmentation-labelled pixel belongs to this object (nearest by Euclidean distance; ties broken by
scipy's distance transform rather than meds's C loop).
"""
import numpy as np
from scipy import ndimage

from . import util  # noqa: F401


class MEDS:
    @property
    def size(self):
        return self._cat.size

    def get_cat(self):
        return self._cat

    def get_image_info(self):
        return self._image_info

    def _check_indices(self, iobj, icutout=None):
        if iobj < 0 or iobj >= self._cat.size:
            raise ValueError(f"object index {iobj} out of range")
        if icutout is not None and (icutout < 0 or icutout >= self._cat["ncutout"][iobj]):
            raise ValueError(f"cutout index {icutout} out of range")

    def get_jacobian(self, iobj, icutout):
        c = self._cat
        return dict(row0=c["cutout_row"][iobj, icutout], col0=c["cutout_col"][iobj, icutout],
                    dudrow=c["dudrow"][iobj, icutout], dudcol=c["dudcol"][iobj, icutout],
                    dvdrow=c["dvdrow"][iobj, icutout], dvdcol=c["dvdcol"][iobj, icutout])

    def get_uberseg(self, iobj, icutout, fast=True):
        weight = self.get_cutout(iobj, icutout, type="weight").copy()
        seg = self.get_cutout(iobj, icutout, type="seg")
        sid = self._cat["number"][iobj]
        labelled = seg > 0
        if not (seg == sid).any() or labelled.all() and np.unique(seg).size == 1:
            return weight
        if np.unique(seg[labelled]).size == 1:
            return weight
        idx = ndimage.distance_transform_edt(~labelled, return_distances=False, return_indices=True)
        nearest = seg[idx[0], idx[1]]
        weight[nearest != sid] = 0.0
        return weight

    def get_cweight_cutout(self, iobj, icutout, restrict_to_seg=False):
        weight = self.get_cutout(iobj, icutout, type="weight").copy()
        seg = self.get_cutout(iobj, icutout, type="seg")
        sid = self._cat["number"][iobj]
        if restrict_to_seg:
            weight[seg != sid] = 0.0
        else:
            weight[(seg != 0) & (seg != sid)] = 0.0
        return weight

    def get_cseg_weight(self, iobj, icutout, use_canonical_cen=False):
        raise NotImplementedError("cseg weights are not used in the UNIONS configuration")
