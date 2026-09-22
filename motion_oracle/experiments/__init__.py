"""The three evaluation studies the project is assessed on.

``oracle_accuracy``  How good is the oracle? Accuracy against known reference
                     positions (a tape measure on hardware, exact truth in
                     simulation), the calibration error budget, and agreement
                     between the two independent measurement modes.

``sensitivity``      What is the smallest regression the suite can detect? Sweep
                     an injected fault from zero upwards and find the magnitude
                     detected with 90 % power.

``sprt_vs_fixed``    How many runs does a decision actually cost, sequentially
                     versus a naive fixed count, at matched error rates?
"""

from __future__ import annotations

from .common import RunBatch, run_batch, batch_from_store
from .oracle_accuracy import OracleAccuracyReport, run_oracle_accuracy
from .sensitivity import SensitivityReport, run_sensitivity
from .sprt_vs_fixed import SprtStudyReport, run_sprt_vs_fixed

__all__ = [
    "RunBatch", "run_batch", "batch_from_store",
    "OracleAccuracyReport", "run_oracle_accuracy",
    "SensitivityReport", "run_sensitivity",
    "SprtStudyReport", "run_sprt_vs_fixed",
]
