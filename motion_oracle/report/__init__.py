"""Reporting: plots, an HTML release report and JUnit XML for CI."""

from __future__ import annotations

from .plots import (
    plot_error_timeseries,
    plot_metric_distribution,
    plot_operating_characteristic,
    plot_oracle_accuracy,
    plot_sensitivity,
    plot_sprt_path,
    plot_trajectories,
    save_all_run_plots,
)
from .html import build_report
from .junit import write_junit

__all__ = [
    "plot_trajectories", "plot_error_timeseries", "plot_metric_distribution",
    "plot_sprt_path", "plot_operating_characteristic", "plot_sensitivity",
    "plot_oracle_accuracy", "save_all_run_plots", "build_report", "write_junit",
]
