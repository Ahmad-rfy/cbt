"""
Comprehensive tests for post_processing/run_results/benchmarks/fio.py

Tests cover error handling, edge cases, and time-series data processing.
"""

# pylint: disable=protected-access

import json
import logging
import shutil
import tempfile
from pathlib import Path
from typing import Any, Union
from unittest.mock import Mock, patch

import pandas as pd
import pytest

from post_processing.parsers.timestamp_aligner import TimestampAligner
from post_processing.post_processing_types import TimeSeriesFormatType
from post_processing.run_results.benchmarks.fio import FIO

_JOB_START_MS = 1797501600400  # 2026-12-17 10:00:00.400 UTC

# The shape of a single read/write section in fio's JSON output, as taken by the metric extraction helpers
_JobData = dict[str, Union[int, float, dict[str, Union[int, float]]]]


def _extract_int_metric(fio: FIO, job_data: _JobData, key: str) -> int:
    """Call FIO._extract_int_metric directly: constructing an FIO wraps its error in a generic ValueError"""
    # pylint: disable-next=protected-access
    return fio._extract_int_metric(job_data, key, "read")


def _extract_float_metric(fio: FIO, job_data: _JobData, key: str) -> float:
    """Call FIO._extract_float_metric directly: constructing an FIO wraps its error in a generic ValueError"""
    # pylint: disable-next=protected-access
    return fio._extract_float_metric(job_data, key, "read")


class TestFIOExtractMetrics:
    """Test metric extraction helper methods."""

    def test_extract_int_metric_success(self) -> None:
        """Test successful integer metric extraction."""
        with tempfile.TemporaryDirectory() as tmpdir:
            test_file = Path(tmpdir) / "test.json"
            test_data = {
                "global options": {
                    "bs": "4K",
                    "rw": "randread",
                    "iodepth": "4",
                    "numjobs": "1",
                    "runtime": "60",
                },
                "jobs": [
                    {
                        "read": {
                            "io_bytes": 1000,
                            "bw_bytes": 100,
                            "iops": 10.0,
                            "total_ios": 50,
                            "clat_ns": {"mean": 5000.0, "stddev": 500.0},
                        },
                        "write": {
                            "io_bytes": 0,
                            "bw_bytes": 0,
                            "iops": 0.0,
                            "total_ios": 0,
                            "clat_ns": {"mean": 0.0, "stddev": 0.0},
                        },
                    }
                ],
            }

            with open(test_file, "w", encoding="utf8") as f:
                json.dump(test_data, f)

            fio = FIO(test_file)
            job_data: _JobData = {"io_bytes": 1000, "total_ios": 50}

            result = _extract_int_metric(fio, job_data, "io_bytes")
            assert result == 1000

    def test_extract_int_metric_missing(self) -> None:
        """Test integer metric extraction with missing key."""
        with tempfile.TemporaryDirectory() as tmpdir:
            test_file = Path(tmpdir) / "test.json"
            test_data = {
                "global options": {
                    "bs": "4K",
                    "rw": "randread",
                    "iodepth": "4",
                    "numjobs": "1",
                    "runtime": "60",
                },
                "jobs": [
                    {
                        "read": {
                            "io_bytes": 1000,
                            "bw_bytes": 100,
                            "iops": 10.0,
                            "total_ios": 50,
                            "clat_ns": {"mean": 5000.0, "stddev": 500.0},
                        },
                        "write": {
                            "io_bytes": 0,
                            "bw_bytes": 0,
                            "iops": 0.0,
                            "total_ios": 0,
                            "clat_ns": {"mean": 0.0, "stddev": 0.0},
                        },
                    }
                ],
            }

            with open(test_file, "w", encoding="utf8") as f:
                json.dump(test_data, f)

            fio = FIO(test_file)
            job_data: _JobData = {"io_bytes": 1000}

            with pytest.raises(ValueError, match="Missing or invalid 'total_ios'"):
                _extract_int_metric(fio, job_data, "total_ios")

    def test_extract_int_metric_wrong_type(self) -> None:
        """Test integer metric extraction with wrong type."""
        with tempfile.TemporaryDirectory() as tmpdir:
            test_file = Path(tmpdir) / "test.json"
            test_data = {
                "global options": {
                    "bs": "4K",
                    "rw": "randread",
                    "iodepth": "4",
                    "numjobs": "1",
                    "runtime": "60",
                },
                "jobs": [
                    {
                        "read": {
                            "io_bytes": 1000,
                            "bw_bytes": 100,
                            "iops": 10.0,
                            "total_ios": 50,
                            "clat_ns": {"mean": 5000.0, "stddev": 500.0},
                        },
                        "write": {
                            "io_bytes": 0,
                            "bw_bytes": 0,
                            "iops": 0.0,
                            "total_ios": 0,
                            "clat_ns": {"mean": 0.0, "stddev": 0.0},
                        },
                    }
                ],
            }

            with open(test_file, "w", encoding="utf8") as f:
                json.dump(test_data, f)

            fio = FIO(test_file)
            job_data: _JobData = {"io_bytes": "not_an_int"}  # type: ignore[dict-item]

            with pytest.raises(ValueError, match="expected int, got str"):
                _extract_int_metric(fio, job_data, "io_bytes")

    def test_extract_float_metric_success(self) -> None:
        """Test successful float metric extraction."""
        with tempfile.TemporaryDirectory() as tmpdir:
            test_file = Path(tmpdir) / "test.json"
            test_data = {
                "global options": {
                    "bs": "4K",
                    "rw": "randread",
                    "iodepth": "4",
                    "numjobs": "1",
                    "runtime": "60",
                },
                "jobs": [
                    {
                        "read": {
                            "io_bytes": 1000,
                            "bw_bytes": 100,
                            "iops": 10.5,
                            "total_ios": 50,
                            "clat_ns": {"mean": 5000.0, "stddev": 500.0},
                        },
                        "write": {
                            "io_bytes": 0,
                            "bw_bytes": 0,
                            "iops": 0.0,
                            "total_ios": 0,
                            "clat_ns": {"mean": 0.0, "stddev": 0.0},
                        },
                    }
                ],
            }

            with open(test_file, "w", encoding="utf8") as f:
                json.dump(test_data, f)

            fio = FIO(test_file)
            job_data: _JobData = {"iops": 10.5}

            result = _extract_float_metric(fio, job_data, "iops")
            assert result == 10.5

    def test_extract_float_metric_from_int(self) -> None:
        """Test float metric extraction accepts integers."""
        with tempfile.TemporaryDirectory() as tmpdir:
            test_file = Path(tmpdir) / "test.json"
            test_data = {
                "global options": {
                    "bs": "4K",
                    "rw": "randread",
                    "iodepth": "4",
                    "numjobs": "1",
                    "runtime": "60",
                },
                "jobs": [
                    {
                        "read": {
                            "io_bytes": 1000,
                            "bw_bytes": 100,
                            "iops": 10,
                            "total_ios": 50,
                            "clat_ns": {"mean": 5000.0, "stddev": 500.0},
                        },
                        "write": {
                            "io_bytes": 0,
                            "bw_bytes": 0,
                            "iops": 0.0,
                            "total_ios": 0,
                            "clat_ns": {"mean": 0.0, "stddev": 0.0},
                        },
                    }
                ],
            }

            with open(test_file, "w", encoding="utf8") as f:
                json.dump(test_data, f)

            fio = FIO(test_file)
            job_data: _JobData = {"iops": 10}

            result = _extract_float_metric(fio, job_data, "iops")
            assert result == 10.0

    def test_extract_float_metric_wrong_type(self) -> None:
        """Test float metric extraction with wrong type."""
        with tempfile.TemporaryDirectory() as tmpdir:
            test_file = Path(tmpdir) / "test.json"
            test_data = {
                "global options": {
                    "bs": "4K",
                    "rw": "randread",
                    "iodepth": "4",
                    "numjobs": "1",
                    "runtime": "60",
                },
                "jobs": [
                    {
                        "read": {
                            "io_bytes": 1000,
                            "bw_bytes": 100,
                            "iops": 10.0,
                            "total_ios": 50,
                            "clat_ns": {"mean": 5000.0, "stddev": 500.0},
                        },
                        "write": {
                            "io_bytes": 0,
                            "bw_bytes": 0,
                            "iops": 0.0,
                            "total_ios": 0,
                            "clat_ns": {"mean": 0.0, "stddev": 0.0},
                        },
                    }
                ],
            }

            with open(test_file, "w", encoding="utf8") as f:
                json.dump(test_data, f)

            fio = FIO(test_file)
            job_data: _JobData = {"iops": "not_a_float"}  # type: ignore[dict-item]

            with pytest.raises(ValueError, match="expected float, got str"):
                _extract_float_metric(fio, job_data, "iops")


class TestFIOGetIODetails:
    """Test _get_io_details method with various scenarios."""

    def test_get_io_details_with_invalid_job_data(self) -> None:
        """Test IO details extraction with invalid job data structure."""
        with tempfile.TemporaryDirectory() as tmpdir:
            test_file = Path(tmpdir) / "test.json"
            test_data = {
                "global options": {
                    "bs": "4K",
                    "rw": "randread",
                    "iodepth": "4",
                    "numjobs": "1",
                    "runtime": "60",
                },
                "jobs": [
                    {
                        "read": "not_a_dict",  # Invalid: should be dict
                        "write": {
                            "io_bytes": 0,
                            "bw_bytes": 0,
                            "iops": 0.0,
                            "total_ios": 0,
                            "clat_ns": {"mean": 0.0, "stddev": 0.0},
                        },
                    }
                ],
            }

            with open(test_file, "w", encoding="utf8") as f:
                json.dump(test_data, f)

            fio = FIO(test_file)
            # Should handle invalid data gracefully and return zero values
            io_details = fio.io_details
            assert io_details["total_ios"] == "0"

    def test_get_io_details_missing_clat_ns(self) -> None:
        """Test IO details extraction with missing clat_ns."""
        with tempfile.TemporaryDirectory() as tmpdir:
            test_file = Path(tmpdir) / "test.json"
            test_data = {
                "global options": {
                    "bs": "4K",
                    "rw": "randread",
                    "iodepth": "4",
                    "numjobs": "1",
                    "runtime": "60",
                },
                "jobs": [
                    {
                        "read": {
                            "io_bytes": 1000,
                            "bw_bytes": 100,
                            "iops": 10.0,
                            "total_ios": 50,
                            # Missing clat_ns
                        },
                        "write": {
                            "io_bytes": 0,
                            "bw_bytes": 0,
                            "iops": 0.0,
                            "total_ios": 0,
                            "clat_ns": {"mean": 0.0, "stddev": 0.0},
                        },
                    }
                ],
            }

            with open(test_file, "w", encoding="utf8") as f:
                json.dump(test_data, f)

            with pytest.raises(ValueError, match="Invalid job data structure"):
                FIO(test_file)

    def test_get_io_details_zero_total_ios(self) -> None:
        """Test IO details when total_ios is zero."""
        with tempfile.TemporaryDirectory() as tmpdir:
            test_file = Path(tmpdir) / "test.json"
            test_data = {
                "global options": {
                    "bs": "4K",
                    "rw": "randread",
                    "iodepth": "4",
                    "numjobs": "1",
                    "runtime": "60",
                },
                "jobs": [
                    {
                        "read": {
                            "io_bytes": 0,
                            "bw_bytes": 0,
                            "iops": 0.0,
                            "total_ios": 0,
                            "clat_ns": {"mean": 0.0, "stddev": 0.0},
                        },
                        "write": {
                            "io_bytes": 0,
                            "bw_bytes": 0,
                            "iops": 0.0,
                            "total_ios": 0,
                            "clat_ns": {"mean": 0.0, "stddev": 0.0},
                        },
                    }
                ],
            }

            with open(test_file, "w", encoding="utf8") as f:
                json.dump(test_data, f)

            fio = FIO(test_file)
            io_details = fio.io_details

            assert io_details["total_ios"] == "0"
            assert io_details["iops"] == "0.0"
            assert io_details["latency"] == "0.0"

    def test_get_io_details_with_extra_job_keys(self) -> None:
        """Test IO details extraction ignores non-read/write keys."""
        with tempfile.TemporaryDirectory() as tmpdir:
            test_file = Path(tmpdir) / "test.json"
            test_data = {
                "global options": {
                    "bs": "4K",
                    "rw": "randread",
                    "iodepth": "4",
                    "numjobs": "1",
                    "runtime": "60",
                },
                "jobs": [
                    {
                        "jobname": "test_job",  # Should be ignored
                        "sys_cpu": 5.5,  # Should be ignored
                        "read": {
                            "io_bytes": 1000,
                            "bw_bytes": 100,
                            "iops": 10.0,
                            "total_ios": 50,
                            "clat_ns": {"mean": 5000.0, "stddev": 500.0},
                        },
                        "write": {
                            "io_bytes": 0,
                            "bw_bytes": 0,
                            "iops": 0.0,
                            "total_ios": 0,
                            "clat_ns": {"mean": 0.0, "stddev": 0.0},
                        },
                    }
                ],
            }

            with open(test_file, "w", encoding="utf8") as f:
                json.dump(test_data, f)

            fio = FIO(test_file)
            io_details = fio.io_details

            # Should process successfully, ignoring extra keys
            assert io_details["total_ios"] == "50"


# Three samples 100 ms apart, as fio writes them when log_avg_msec is 100
_SAMPLES_100MS_APART: tuple[int, ...] = (150, 250, 350)


def _write_fio_output(directory: Path, **global_options: str) -> Path:
    """
    Write a single job FIO json output file called output.0 and return its path.

    The global options are those of a 32k sequential read at iodepth 4, plus any given as keywords.
    """
    output = {
        "global options": {
            "bs": "32768",
            "rw": "read",
            "iodepth": "4",
            "numjobs": "1",
            "runtime": "90",
            **global_options,
        },
        "jobs": [
            {
                "read": {
                    "io_bytes": 1000,
                    "bw_bytes": 100,
                    "iops": 10.0,
                    "total_ios": 50,
                    "clat_ns": {"mean": 5000.0, "stddev": 500.0},
                },
                "write": {
                    "io_bytes": 0,
                    "bw_bytes": 0,
                    "iops": 0.0,
                    "total_ios": 0,
                    "clat_ns": {"mean": 0.0, "stddev": 0.0},
                },
            }
        ],
    }
    output_file = directory / "output.0"
    output_file.write_text(json.dumps(output), encoding="utf8")
    return output_file


def _write_timeseries_logs(directory: Path, timestamps_ms: tuple[int, ...]) -> None:
    """Write iops, bw and clat logs for output.0 with one sample at each of the given times."""
    for metric, value in (("iops", 1500), ("bw", 100), ("clat", 5000000)):
        lines = [f"{timestamp}, {value}, 0, 32768, 0" for timestamp in timestamps_ms]
        (directory / f"output.0_{metric}.1.log").write_text("\n".join(lines) + "\n", encoding="utf8")


def _get_timeseries(directory: Path, timestamps_ms: tuple[int, ...], **global_options: str) -> TimeSeriesFormatType:
    """Build an FIO result from output.0 and its logs and return the time series it produces."""
    output_file = _write_fio_output(directory, **global_options)
    _write_timeseries_logs(directory, timestamps_ms)

    timeseries = FIO(output_file).get_timeseries_data()

    assert timeseries is not None, "Expected time series data for a directory with logs"
    return timeseries


class TestFIOGetLogAvgMsec:
    """
    Test that the log averaging interval fio was run with sets the time series window.

    Samples written by fio with log_avg_msec=100 are already averages over 100 ms, so they must not
    be summed into larger windows.
    """

    def test_log_avg_msec_is_kept_in_global_options(self, tmp_path: Path) -> None:
        """log_avg_msec is part of the global options fio reports, so it is available from the result."""
        fio = FIO(_write_fio_output(tmp_path, log_avg_msec="100"))

        assert fio.global_options["log_avg_msec"] == "100"

    def test_window_is_the_log_avg_msec_that_fio_ran_with(self, tmp_path: Path) -> None:
        """With log_avg_msec 100 each sample is its own window, rather than all three being summed."""
        timeseries = _get_timeseries(tmp_path, _SAMPLES_100MS_APART, log_avg_msec="100")

        assert timeseries["metadata"]["log_avg_msec"] == 100
        assert len(timeseries["timeseries"]) == 3
        assert [point["iops"] for point in timeseries["timeseries"]] == [1500, 1500, 1500]

    def test_window_defaults_to_one_second_when_log_avg_msec_was_not_set(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Without log_avg_msec fio logs every I/O; the default window sums them, and that is not an error."""
        with caplog.at_level(logging.WARNING, logger="cbt.formatter"):
            timeseries = _get_timeseries(tmp_path, _SAMPLES_100MS_APART)

        assert timeseries["metadata"]["log_avg_msec"] == 1000
        assert len(timeseries["timeseries"]) == 1
        assert timeseries["timeseries"][0]["iops"] == 4500
        assert "log_avg_msec" not in caplog.text, "A missing log_avg_msec must not produce a warning"

    def test_log_avg_msec_of_zero_is_the_same_as_not_setting_it(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """0 is fio's default and means every I/O is logged, so it is not kept and does not warn."""
        with caplog.at_level(logging.WARNING, logger="cbt.formatter"):
            timeseries = _get_timeseries(tmp_path, _SAMPLES_100MS_APART, log_avg_msec="0")

        assert "log_avg_msec" not in FIO(tmp_path / "output.0").global_options
        assert timeseries["metadata"]["log_avg_msec"] == 1000
        assert len(timeseries["timeseries"]) == 1
        assert timeseries["timeseries"][0]["iops"] == 4500
        assert "Invalid log_avg_msec" not in caplog.text, "A log_avg_msec of 0 must not produce a warning"

    @pytest.mark.parametrize(
        "value, warning",
        [
            ("-100", "Invalid log_avg_msec value -100 (must be positive), using default 1000"),
            ("invalid", "Cannot convert log_avg_msec 'invalid' to int"),
        ],
        ids=["negative", "not_a_number"],
    )
    def test_invalid_log_avg_msec_falls_back_to_the_default_and_warns(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture, value: str, warning: str
    ) -> None:
        """A log_avg_msec that is not a positive integer is replaced by 1000, with a warning saying so."""
        with caplog.at_level(logging.WARNING, logger="cbt.formatter"):
            timeseries = _get_timeseries(tmp_path, _SAMPLES_100MS_APART, log_avg_msec=value)

        assert timeseries["metadata"]["log_avg_msec"] == 1000
        assert warning in caplog.text


class TestFIOLatencyPercentilesWithAveragedLogs:
    """
    Test that latency percentiles are only reported when the clat log can support them.

    With log_avg_msec set, fio writes one averaged latency per interval. A percentile of a single average is
    that average, so p50, p95 and p99 would all just repeat the mean latency.
    """

    @pytest.mark.parametrize("log_avg_msec", ["100", "1000"], ids=["100ms", "1000ms"])
    def test_percentiles_are_not_reported_when_log_avg_msec_was_set(self, tmp_path: Path, log_avg_msec: str) -> None:
        """The percentile series are left out rather than being copies of the mean latency."""
        timeseries = _get_timeseries(tmp_path, _SAMPLES_100MS_APART, log_avg_msec=log_avg_msec)

        for point in timeseries["timeseries"]:
            assert point["mean_latency_ms"] > 0.0, "The mean latency is still reported"
            assert point["p50_latency_ms"] == 0.0
            assert point["p95_latency_ms"] == 0.0
            assert point["p99_latency_ms"] == 0.0

    @pytest.mark.parametrize("options", [{}, {"log_avg_msec": "0"}], ids=["not_set", "zero"])
    def test_percentiles_are_reported_when_log_avg_msec_was_not_set_or_is_zero(
        self, tmp_path: Path, options: dict[str, str]
    ) -> None:
        """Without log_avg_msec, or with the default of 0, fio logs every I/O, so the percentiles are real."""
        timeseries = _get_timeseries(tmp_path, _SAMPLES_100MS_APART, **options)

        assert len(timeseries["timeseries"]) == 1
        point = timeseries["timeseries"][0]
        assert point["p50_latency_ms"] == pytest.approx(5.0)
        assert point["p95_latency_ms"] == pytest.approx(5.0)
        assert point["p99_latency_ms"] == pytest.approx(5.0)

    def test_suppressing_percentiles_is_logged(self, tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
        """The reason the percentiles are missing is recorded, so their absence can be explained."""
        with caplog.at_level(logging.INFO, logger="cbt.formatter"):
            _get_timeseries(tmp_path, _SAMPLES_100MS_APART, log_avg_msec="100")

        assert "log_avg_msec" in caplog.text
        assert "percentile" in caplog.text


class TestFIOGetTimeseriesData:
    """Test get_timeseries_data method."""

    def test_get_timeseries_data_no_logs(self) -> None:
        """Test timeseries data when no log files exist."""
        with tempfile.TemporaryDirectory() as tmpdir:
            test_file = Path(tmpdir) / "test.json"
            test_data = {
                "global options": {
                    "bs": "4K",
                    "rw": "randread",
                    "iodepth": "4",
                    "numjobs": "1",
                    "runtime": "60",
                },
                "jobs": [
                    {
                        "read": {
                            "io_bytes": 1000,
                            "bw_bytes": 100,
                            "iops": 10.0,
                            "total_ios": 50,
                            "clat_ns": {"mean": 5000.0, "stddev": 500.0},
                        },
                        "write": {
                            "io_bytes": 0,
                            "bw_bytes": 0,
                            "iops": 0.0,
                            "total_ios": 0,
                            "clat_ns": {"mean": 0.0, "stddev": 0.0},
                        },
                    }
                ],
            }

            with open(test_file, "w", encoding="utf8") as f:
                json.dump(test_data, f)

            fio = FIO(test_file)
            result = fio.get_timeseries_data()

            # Should return None when no logs found
            assert result is None

    def test_get_timeseries_data_directory_not_exists(self) -> None:
        """Test timeseries data when directory doesn't exist."""
        with tempfile.TemporaryDirectory() as tmpdir:
            test_file = Path(tmpdir) / "test.json"
            test_data = {
                "global options": {
                    "bs": "4K",
                    "rw": "randread",
                    "iodepth": "4",
                    "numjobs": "1",
                    "runtime": "60",
                },
                "jobs": [
                    {
                        "read": {
                            "io_bytes": 1000,
                            "bw_bytes": 100,
                            "iops": 10.0,
                            "total_ios": 50,
                            "clat_ns": {"mean": 5000.0, "stddev": 500.0},
                        },
                        "write": {
                            "io_bytes": 0,
                            "bw_bytes": 0,
                            "iops": 0.0,
                            "total_ios": 0,
                            "clat_ns": {"mean": 0.0, "stddev": 0.0},
                        },
                    }
                ],
            }

            with open(test_file, "w", encoding="utf8") as f:
                json.dump(test_data, f)

            fio = FIO(test_file)
            # The results file has been read, so the directory it came from can now go away
            shutil.rmtree(tmpdir)

            result = fio.get_timeseries_data()

            # Should return None gracefully
            assert result is None

    @pytest.mark.parametrize(
        "test_file_name",
        [
            "output.0",
            "json_output.0",
        ],
    )
    @patch("post_processing.run_results.benchmarks.fio.FIOLogParser")
    @patch("post_processing.run_results.benchmarks.fio.FIOTimeSeriesParser")
    def test_get_timeseries_data_with_parameterized_file_patterns(
        self, mock_parser_ts_class: Any, mock_parser_class: Any, test_file_name: str
    ) -> None:
        """Test timeseries data processing for supported result file naming patterns."""
        with tempfile.TemporaryDirectory() as tmpdir:
            log_dir = Path(tmpdir)
            test_file = log_dir / test_file_name

            # Create mock log files with standard naming: output.X_*.log
            (log_dir / "output.0_iops.1.log").touch()
            (log_dir / "output.0_clat.1.log").touch()
            (log_dir / "output.0_bw.1.log").touch()

            test_data = {
                "global options": {
                    "bs": "4K",
                    "rw": "randread",
                    "iodepth": "4",
                    "numjobs": "1",
                    "runtime": "60",
                },
                "jobs": [
                    {
                        "read": {
                            "io_bytes": 1000,
                            "bw_bytes": 100,
                            "iops": 10.0,
                            "total_ios": 50,
                            "clat_ns": {"mean": 5000.0, "stddev": 500.0},
                        },
                        "write": {
                            "io_bytes": 0,
                            "bw_bytes": 0,
                            "iops": 0.0,
                            "total_ios": 0,
                            "clat_ns": {"mean": 0.0, "stddev": 0.0},
                        },
                    }
                ],
            }

            with open(test_file, "w", encoding="utf8") as f:
                json.dump(test_data, f)

            # Setup mocks
            mock_parser = Mock()
            mock_parser.parse_and_combine_logs.return_value = Mock()  # Return non-None DataFrame
            mock_parser_class.return_value = mock_parser

            mock_timeseries_parser = Mock()
            mock_formatted_output: Any = {"test": "data"}
            mock_timeseries_parser.get_formatted_output.return_value = mock_formatted_output
            mock_parser_ts_class.return_value = mock_timeseries_parser

            fio = FIO(test_file)
            result = fio.get_timeseries_data()

            # Should process and return the formatted output
            assert result == mock_formatted_output
            mock_timeseries_parser.process.assert_called_once()
            parser_call_patterns = [call.args[2] for call in mock_parser.parse_and_combine_logs.call_args_list]
            assert "output.0_iops.*.log" in parser_call_patterns
            assert "output.0_clat.*.log" in parser_call_patterns
            assert "output.0_bw.*.log" in parser_call_patterns
            assert all("output.1_" not in pattern for pattern in parser_call_patterns)

            if test_file_name.startswith("json_"):
                assert all("json_output" not in pattern for pattern in parser_call_patterns)

    @patch("post_processing.run_results.benchmarks.fio.TimestampAligner")
    @patch("post_processing.run_results.benchmarks.fio.FIOLogParser")
    @patch("post_processing.run_results.benchmarks.fio.FIOTimeSeriesParser")
    # The test wires up three mocked collaborators and the dataframes each one hands back
    # pylint: disable-next=too-many-locals
    def test_get_timeseries_data_with_percentile_calculation(
        self, mock_parser_ts_class: Any, mock_parser_class: Any, mock_aligner_class: Any
    ) -> None:
        """Test that percentiles are calculated from clat data."""
        with tempfile.TemporaryDirectory() as tmpdir:
            log_dir = Path(tmpdir)
            test_file = log_dir / "output.0"

            # Create mock log files
            (log_dir / "output.0_iops.1.log").touch()
            (log_dir / "output.0_clat.1.log").touch()
            (log_dir / "output.0_bw.1.log").touch()

            test_data = {
                "global options": {
                    "bs": "4K",
                    "rw": "randwrite",
                    "iodepth": "4",
                    "numjobs": "1",
                    "runtime": "60",
                },
                "jobs": [
                    {
                        "read": {
                            "io_bytes": 0,
                            "bw_bytes": 0,
                            "iops": 0.0,
                            "total_ios": 0,
                            "clat_ns": {"mean": 0.0, "stddev": 0.0},
                        },
                        "write": {
                            "io_bytes": 1000,
                            "bw_bytes": 100,
                            "iops": 10.0,
                            "total_ios": 50,
                            "clat_ns": {"mean": 5000.0, "stddev": 500.0},
                        },
                    }
                ],
            }

            with open(test_file, "w", encoding="utf8") as f:
                json.dump(test_data, f)

            # Setup mock parser to return clat data
            mock_parser = Mock()
            mock_clat_df = pd.DataFrame(
                {"timestamp_sec": [1.0, 2.0, 3.0], "latency_ms": [10.0, 15.0, 20.0], "direction": [1, 1, 1]}
            )
            mock_parser.parse_and_combine_logs.side_effect = lambda dir, metric, pattern: (
                mock_clat_df if metric == "clat" else None
            )
            mock_parser_class.return_value = mock_parser

            # Setup mock aligner to return aligned data and percentile data
            mock_aligner = Mock()

            # Mock aligned data (returned by align_and_aggregate)
            mock_aligned_df = pd.DataFrame({"timestamp_sec": [1.0, 2.0, 3.0], "latency_ms": [10.0, 15.0, 20.0]})
            mock_aligner.align_and_aggregate.return_value = mock_aligned_df

            # Mock percentile data (returned by calculate_percentiles)
            mock_percentiles_df = pd.DataFrame(
                {
                    "timestamp_sec": [1.0, 2.0, 3.0],
                    "p50_latency_ms": [12.0, 16.0, 21.0],
                    "p95_latency_ms": [18.0, 22.0, 28.0],
                    "p99_latency_ms": [19.0, 23.0, 29.0],
                }
            )
            mock_aligner.calculate_percentiles.return_value = mock_percentiles_df
            mock_aligner_class.return_value = mock_aligner

            # Setup mock timeseries parser
            mock_timeseries_parser = Mock()
            mock_formatted_output: Any = {"test": "data"}
            mock_timeseries_parser.get_formatted_output.return_value = mock_formatted_output
            mock_parser_ts_class.return_value = mock_timeseries_parser

            fio = FIO(test_file)
            result = fio.get_timeseries_data()

            # Verify TimestampAligner was created with correct window size
            mock_aligner_class.assert_called_once_with(window_size_ms=1000)

            # Verify calculate_percentiles was called with clat data
            mock_aligner.calculate_percentiles.assert_called_once()
            call_args = mock_aligner.calculate_percentiles.call_args
            assert len(call_args[0][0]) == 1  # One dataframe in list
            pd.testing.assert_frame_equal(call_args[0][0][0], mock_clat_df)
            assert call_args[1]["percentiles"] == [50, 95, 99]

            # Verify FIOTimeSeriesParser was called with percentile dataframes
            parser_init_call = mock_parser_ts_class.call_args
            assert parser_init_call[1]["p50_latency_df"] is not None
            assert parser_init_call[1]["p95_latency_df"] is not None
            assert parser_init_call[1]["p99_latency_df"] is not None

            # Verify the percentile dataframes have correct structure
            p50_df = parser_init_call[1]["p50_latency_df"]
            assert "timestamp_sec" in p50_df.columns
            assert "latency_ms" in p50_df.columns

            assert result == mock_formatted_output

    @patch("post_processing.run_results.benchmarks.fio.FIOLogParser")
    @patch("post_processing.run_results.benchmarks.fio.FIOTimeSeriesParser")
    def test_get_timeseries_data_no_clat_data_for_percentiles(
        self, mock_parser_ts_class: Any, mock_parser_class: Any
    ) -> None:
        """Test that percentiles are None when no clat data available."""
        with tempfile.TemporaryDirectory() as tmpdir:
            log_dir = Path(tmpdir)
            test_file = log_dir / "output.0"

            # Create mock log files (but no clat)
            (log_dir / "output.0_iops.1.log").touch()
            (log_dir / "output.0_bw.1.log").touch()

            test_data = {
                "global options": {
                    "bs": "4K",
                    "rw": "randwrite",
                    "iodepth": "4",
                    "numjobs": "1",
                    "runtime": "60",
                },
                "jobs": [
                    {
                        "read": {
                            "io_bytes": 0,
                            "bw_bytes": 0,
                            "iops": 0.0,
                            "total_ios": 0,
                            "clat_ns": {"mean": 0.0, "stddev": 0.0},
                        },
                        "write": {
                            "io_bytes": 1000,
                            "bw_bytes": 100,
                            "iops": 10.0,
                            "total_ios": 50,
                            "clat_ns": {"mean": 5000.0, "stddev": 500.0},
                        },
                    }
                ],
            }

            with open(test_file, "w", encoding="utf8") as f:
                json.dump(test_data, f)

            # Setup mock parser to return None for clat
            mock_parser = Mock()
            mock_parser.parse_and_combine_logs.side_effect = lambda dir, metric, pattern: (
                None if metric == "clat" else Mock()
            )
            mock_parser_class.return_value = mock_parser

            # Setup mock timeseries parser
            mock_timeseries_parser = Mock()
            mock_formatted_output: Any = {"test": "data"}
            mock_timeseries_parser.get_formatted_output.return_value = mock_formatted_output
            mock_parser_ts_class.return_value = mock_timeseries_parser

            fio = FIO(test_file)
            result = fio.get_timeseries_data()

            # Verify FIOTimeSeriesParser was called with None percentile dataframes
            parser_init_call = mock_parser_ts_class.call_args
            assert parser_init_call[1]["p50_latency_df"] is None
            assert parser_init_call[1]["p95_latency_df"] is None
            assert parser_init_call[1]["p99_latency_df"] is None

            assert result == mock_formatted_output

    def test_get_timeseries_data_includes_aligned_top_memory(self) -> None:
        """Verify that top memory snapshots are aligned to the FIO window and included in the output."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            test_file = root / "output.0"

            # Create FIO log files
            (root / "output.0_iops.1.log").write_text("1000, 10, 1, 4096\n")
            (root / "output.0_clat.1.log").write_text("1000, 5000000, 1, 4096\n")
            (root / "output.0_bw.1.log").write_text("1000, 100, 1, 4096\n")

            # Create top/ snapshot directory alongside output
            top_dir = root / "top"
            top_dir.mkdir()
            top_content = (
                "top - 10:00:02 up 1 day\n"
                "  PID USER PR NI VIRT RES SHR S %CPU %MEM TIME+ COMMAND\n"
                " 1234 ceph 20  0 1.0g 100m 10m S 10.0  0.5 0:10 crimson-osd\n"
            )
            (top_dir / "1234.top").write_text(top_content)

            test_data = {
                "global options": {
                    "bs": "4K",
                    "rw": "randwrite",
                    "iodepth": "4",
                    "numjobs": "1",
                    "runtime": "60",
                    "log_avg_msec": "1000",
                },
                "jobs": [
                    {
                        "job_start": _JOB_START_MS,
                        "read": {
                            "io_bytes": 0,
                            "bw_bytes": 0,
                            "iops": 0.0,
                            "total_ios": 0,
                            "clat_ns": {"mean": 0.0, "stddev": 0.0},
                        },
                        "write": {
                            "io_bytes": 1000,
                            "bw_bytes": 100,
                            "iops": 10.0,
                            "total_ios": 50,
                            "clat_ns": {"mean": 5000.0, "stddev": 500.0},
                        },
                    }
                ],
            }
            test_file.write_text(json.dumps(test_data))

            fio = FIO(test_file)
            result = fio.get_timeseries_data()

            assert result is not None
            assert len(result["timeseries"]) > 0
            assert result["timeseries"][0]["timestamp_sec"] == 1.0
            assert result["timeseries"][0]["res_kib"] == 102400.0

    def test_get_timeseries_data_keeps_fio_metrics_when_top_file_is_undecodable(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Verify that an undecodable top file only costs the memory data, and FIO's own metrics are still produced."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            test_file = root / "output.0"

            (root / "output.0_iops.1.log").write_text("1000, 10, 1, 4096\n")
            (root / "output.0_clat.1.log").write_text("1000, 5000000, 1, 4096\n")
            (root / "output.0_bw.1.log").write_text("1000, 100, 1, 4096\n")

            # These bytes are not valid UTF-8, so opening the top file as text raises UnicodeDecodeError
            top_dir = root / "top"
            top_dir.mkdir()
            (top_dir / "1234.top").write_bytes(b"top - 10:00:02 up 1 day\n\xff\xfe\x00\x80\n")

            test_data = {
                "global options": {
                    "bs": "4K",
                    "rw": "randwrite",
                    "iodepth": "4",
                    "numjobs": "1",
                    "runtime": "60",
                    "log_avg_msec": "1000",
                },
                "jobs": [
                    {
                        "job_start": _JOB_START_MS,
                        "read": {
                            "io_bytes": 0,
                            "bw_bytes": 0,
                            "iops": 0.0,
                            "total_ios": 0,
                            "clat_ns": {"mean": 0.0, "stddev": 0.0},
                        },
                        "write": {
                            "io_bytes": 1000,
                            "bw_bytes": 100,
                            "iops": 10.0,
                            "total_ios": 50,
                            "clat_ns": {"mean": 5000.0, "stddev": 500.0},
                        },
                    }
                ],
            }
            test_file.write_text(json.dumps(test_data))

            fio = FIO(test_file)

            with caplog.at_level("WARNING", logger="cbt.formatter"):
                result = fio.get_timeseries_data()

            assert result is not None, "an undecodable top file must not discard the FIO time series"
            assert len(result["timeseries"]) > 0, "FIO's own data points must still be produced"
            assert result["timeseries"][0]["iops"] > 0, "FIO's own metrics must be unaffected"
            assert result["timeseries"][0]["res_kib"] is None, "no memory data is available from the bad top file"
            assert any(
                "top resource" in record.getMessage() and record.levelname == "WARNING" for record in caplog.records
            ), "a warning that the top resource could not be used must be logged"


class TestFIOAlignTopResource:
    """Unit tests for FIO._align_top_resource."""

    def test_align_top_resource_buckets_res_kib_to_common_time_windows(self) -> None:
        """Verify that top resident memory (RES) snapshots are aligned and summed into discrete time windows."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            json_file = root / "json_output.0"
            top_dir = root / "top"
            top_dir.mkdir()

            fio_data = {
                "global options": {
                    "bs": "4K",
                    "rw": "randread",
                    "iodepth": "4",
                    "numjobs": "1",
                    "runtime": "60",
                },
                "jobs": [{"job_start": _JOB_START_MS}],
            }
            json_file.write_text(json.dumps(fio_data))

            # Snapshots at 10:00:02 (100m RES -> 102400 KiB) and 10:00:05 (200m RES -> 204800 KiB)
            top_content = (
                "top - 10:00:02 up 1 day\n"
                "  PID USER PR NI VIRT RES SHR S %CPU %MEM TIME+ COMMAND\n"
                " 1234 ceph 20  0 1.0g 100m 10m S 10.0  0.5 0:10 crimson-osd\n\n"
                "top - 10:00:05 up 1 day\n"
                "  PID USER PR NI VIRT RES SHR S %CPU %MEM TIME+ COMMAND\n"
                " 1234 ceph 20  0 1.0g 200m 10m S 15.0  1.0 0:15 crimson-osd\n"
            )
            (top_dir / "1234.top").write_text(top_content)

            fio = FIO(json_file)
            aligner = TimestampAligner(window_size_ms=1000)

            df = fio._align_top_resource(aligner)

            assert df is not None
            assert list(df.columns) == ["timestamp_sec", "res_kib", "num_samples"]
            assert df["timestamp_sec"].tolist() == [1.0, 4.0]
            assert df["res_kib"].tolist() == [102400.0, 204800.0]

    def test_align_top_resource_missing_top_dir_returns_none(self) -> None:
        """Verify that _align_top_resource returns None without raising errors when the top/ directory is absent."""
        with tempfile.TemporaryDirectory() as tmpdir:
            json_file = Path(tmpdir) / "json_output.0"
            fio_data = {
                "global options": {"bs": "4K", "rw": "randread", "iodepth": "4", "numjobs": "1", "runtime": "60"},
                "jobs": [{"job_start": _JOB_START_MS}],
            }
            json_file.write_text(json.dumps(fio_data))

            fio = FIO(json_file)
            aligner = TimestampAligner(window_size_ms=1000)

            assert fio._align_top_resource(aligner) is None

    def test_align_top_resource_empty_top_dir_returns_none(self) -> None:
        """Verify that _align_top_resource returns None when the top/ directory exists but contains no snapshot files."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            json_file = root / "json_output.0"
            (root / "top").mkdir()
            fio_data = {
                "global options": {"bs": "4K", "rw": "randread", "iodepth": "4", "numjobs": "1", "runtime": "60"},
                "jobs": [{"job_start": _JOB_START_MS}],
            }
            json_file.write_text(json.dumps(fio_data))

            fio = FIO(json_file)
            aligner = TimestampAligner(window_size_ms=1000)

            assert fio._align_top_resource(aligner) is None

    def test_align_top_resource_missing_job_start_returns_none(self) -> None:
        """Verify that _align_top_resource catches ValueError and returns None when FIO JSON output lacks a valid job_start timestamp."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            json_file = root / "json_output.0"
            top_dir = root / "top"
            top_dir.mkdir()
            (top_dir / "1234.top").write_text("top - 10:00:02 up 1 day\n")

            # Missing 'job_start' key
            fio_data = {
                "global options": {"bs": "4K", "rw": "randread", "iodepth": "4", "numjobs": "1", "runtime": "60"},
                "jobs": [{}],
            }
            json_file.write_text(json.dumps(fio_data))

            fio = FIO(json_file)
            aligner = TimestampAligner(window_size_ms=1000)

            assert fio._align_top_resource(aligner) is None

    def test_align_top_resource_pre_job_start_snapshots_floored_to_negative_window(self) -> None:
        """Verify that top snapshots recorded before FIO job start are preserved and floored into negative time window buckets."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            json_file = root / "json_output.0"
            top_dir = root / "top"
            top_dir.mkdir()

            fio_data = {
                "global options": {"bs": "4K", "rw": "randread", "iodepth": "4", "numjobs": "1", "runtime": "60"},
                "jobs": [{"job_start": _JOB_START_MS}],
            }
            json_file.write_text(json.dumps(fio_data))
            top_content = (
                "top - 09:59:59 up 1 day\n"
                "  PID USER PR NI VIRT RES SHR S %CPU %MEM TIME+ COMMAND\n"
                " 1234 ceph 20  0 1.0g 100m 10m S 10.0 0.5 0:10 crimson-osd\n"
            )
            (top_dir / "1234.top").write_text(top_content)

            fio = FIO(json_file)
            aligner = TimestampAligner(window_size_ms=1000)

            df = fio._align_top_resource(aligner)

            assert df is not None
            # 35999 - 36000.4 = -1.4 -> floor window (-1.4 // 1.0) = -2.0
            assert df["timestamp_sec"].tolist() == [-2.0]

    def test_align_top_resource_averages_samples_in_the_same_window(self) -> None:
        """Verify that several top snapshots in one time window give their mean RES"""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            json_file = root / "json_output.0"
            top_dir = root / "top"
            top_dir.mkdir()

            fio_data = {
                "global options": {"bs": "4K", "rw": "randread", "iodepth": "4", "numjobs": "1", "runtime": "60"},
                "jobs": [{"job_start": _JOB_START_MS}],
            }
            json_file.write_text(json.dumps(fio_data))

            # Snapshots at 1.6s (100m RES -> 102400 KiB) and 4.6s (200m RES -> 204800 KiB) after the FIO start
            top_content = (
                "top - 10:00:02 up 1 day\n"
                "  PID USER PR NI VIRT RES SHR S %CPU %MEM TIME+ COMMAND\n"
                " 1234 ceph 20  0 1.0g 100m 10m S 10.0  0.5 0:10 crimson-osd\n\n"
                "top - 10:00:05 up 1 day\n"
                "  PID USER PR NI VIRT RES SHR S %CPU %MEM TIME+ COMMAND\n"
                " 1234 ceph 20  0 1.0g 200m 10m S 15.0  1.0 0:15 crimson-osd\n"
            )
            (top_dir / "1234.top").write_text(top_content)

            fio = FIO(json_file)
            # A 5 second window is longer than the gap between the snapshots, so both land in window 0.0
            aligner = TimestampAligner(window_size_ms=5000)

            df = fio._align_top_resource(aligner)

            assert df is not None
            assert df["timestamp_sec"].tolist() == [0.0]
            assert df["num_samples"].tolist() == [2]
            # Mean of 102400 and 204800.
            assert df["res_kib"].tolist() == [153600.0]

    def test_align_top_resource_warns_when_top_interval_differs_from_fio_interval(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Verify that a warning is logged when top and fio sample at different intervals."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            json_file = root / "json_output.0"
            top_dir = root / "top"
            top_dir.mkdir()

            fio_data = {
                "global options": {
                    "bs": "4K",
                    "rw": "randread",
                    "iodepth": "4",
                    "numjobs": "1",
                    "runtime": "60",
                    "log_avg_msec": "1000",
                },
                "jobs": [{"job_start": _JOB_START_MS}],
            }
            json_file.write_text(json.dumps(fio_data))

            # Snapshots are 2 seconds apart, while FIO logs every 1000ms
            top_content = (
                "top - 10:00:02 up 1 day\n"
                "  PID USER PR NI VIRT RES SHR S %CPU %MEM TIME+ COMMAND\n"
                " 1234 ceph 20  0 1.0g 100m 10m S 10.0  0.5 0:10 crimson-osd\n\n"
                "top - 10:00:04 up 1 day\n"
                "  PID USER PR NI VIRT RES SHR S %CPU %MEM TIME+ COMMAND\n"
                " 1234 ceph 20  0 1.0g 200m 10m S 15.0  1.0 0:15 crimson-osd\n"
            )
            (top_dir / "1234.top").write_text(top_content)

            fio = FIO(json_file)
            aligner = TimestampAligner(window_size_ms=1000)

            with caplog.at_level("WARNING", logger="cbt.formatter"):
                fio._align_top_resource(aligner)

            assert any(
                "interval" in record.getMessage() and record.levelname == "WARNING" for record in caplog.records
            ), "a warning about the top and fio intervals differing must be logged"


# Made with Bob
