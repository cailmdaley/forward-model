"""genshear: shear estimation for UNIONS.

The estimator contract is in ``genshear.interface``; the B-Stein estimators (note 20)
are in ``genshear.api``: ``measure(batch, Config())``, or the ``GaussFit`` and
``Moments`` classes for the validation harness.
"""
from genshear.interface import ShearEstimate, ShearEstimator, StampBatch

__all__ = ["ShearEstimate", "ShearEstimator", "StampBatch"]
