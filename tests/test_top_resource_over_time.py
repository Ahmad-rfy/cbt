"""
Unit tests for TopResourceOverTime class
"""

# pylint: disable=protected-access

import json
import tempfile
from pathlib import Path
from unittest import mock

import pandas as pd
import pytest

from post_processing.post_processing_types import TopTimeSeriesDataPoint
from post_processing.run_results.resources.top_resource_over_time import TopResourceOverTime

# ---------------------------------------------------------------------------
# Shared fixture helpers
# ---------------------------------------------------------------------------

# A minimal two-snapshot top -b output for a single PID.
# Snapshot 1 (timestamp 14:32:01): one thread at 25.0 % CPU, 100m RES → snapshot total = 25.0
# Snapshot 2 (timestamp 14:32:02): one thread at 35.0 % CPU, 200m RES → snapshot total = 35.0
# With cpu_count=4: normalised CPU = 25.0 / 4 = 6.25, then 35.0 / 4 = 8.75
# RES: 100m = 100 * 1024 = 102400.00 KiB, then 200m = 200 * 1024 = 204800.00 KiB
SINGLE_PID_TWO_SNAPSHOTS = """\
top - 14:32:01 up 2 days,  3:10,  0 users,  load average: 6.06, 7.09, 8.13
Tasks:   1 total,   0 running,   1 sleeping,   0 stopped,   0 zombie
%Cpu(s): 12.3 us,  4.1 sy,  0.0 ni, 83.2 id,  0.3 wa
MiB Mem : 376023.2 total, 333174.8 free,  38078.1 used

  PID USER      PR  NI    VIRT    RES    SHR S  %CPU  %MEM     TIME+ COMMAND
12345 ceph      20   0  1.234g 100m  12.0m S  25.0   0.6   1:23.45 crimson-osd

top - 14:32:02 up 2 days,  3:10,  0 users,  load average: 6.06, 7.09, 8.13
Tasks:   1 total,   0 running,   1 sleeping,   0 stopped,   0 zombie
%Cpu(s): 13.1 us,  3.9 sy,  0.0 ni, 82.6 id,  0.4 wa
MiB Mem : 376023.2 total, 333174.8 free,  38078.1 used

  PID USER      PR  NI    VIRT    RES    SHR S  %CPU  %MEM     TIME+ COMMAND
12345 ceph      20   0  1.234g 200m  12.0m S  35.0   0.8   1:24.50 crimson-osd
"""

# Snapshots deliberately out of chronological order.
SINGLE_PID_REVERSED_SNAPSHOTS = """\
top - 14:32:02 up 2 days,  3:10,  0 users,  load average: 6.06, 7.09, 8.13
Tasks:   1 total,   0 running,   1 sleeping,   0 stopped,   0 zombie
%Cpu(s): 13.1 us,  3.9 sy,  0.0 ni, 82.6 id,  0.4 wa
MiB Mem : 376023.2 total, 333174.8 free,  38078.1 used

  PID USER      PR  NI    VIRT    RES    SHR S  %CPU  %MEM     TIME+ COMMAND
12345 ceph      20   0  1.234g 200m  12.0m S  35.0   0.8   1:24.50 crimson-osd

top - 14:32:01 up 2 days,  3:10,  0 users,  load average: 6.06, 7.09, 8.13
Tasks:   1 total,   0 running,   1 sleeping,   0 stopped,   0 zombie
%Cpu(s): 12.3 us,  4.1 sy,  0.0 ni, 83.2 id,  0.3 wa
MiB Mem : 376023.2 total, 333174.8 free,  38078.1 used

  PID USER      PR  NI    VIRT    RES    SHR S  %CPU  %MEM     TIME+ COMMAND
12345 ceph      20   0  1.234g 100m  12.0m S  25.0   0.6   1:23.45 crimson-osd
"""
_CPU_COUNT = 4

# Snapshots crossing midnight: snapshot 1 at 23:59:55, snapshot 2 at 00:00:05.
# With fio job start at 23:59:50.000 UTC, elapsed times should be 5.0 s and 15.0 s.
SINGLE_PID_MIDNIGHT_SNAPSHOTS = """\
top - 23:59:55 up 2 days,  3:10,  0 users,  load average: 6.06, 7.09, 8.13
Tasks:   1 total,   0 running,   1 sleeping,   0 stopped,   0 zombie
%Cpu(s): 12.3 us,  4.1 sy,  0.0 ni, 83.2 id,  0.3 wa
MiB Mem : 376023.2 total, 333174.8 free,  38078.1 used

  PID USER      PR  NI    VIRT    RES    SHR S  %CPU  %MEM     TIME+ COMMAND
12345 ceph      20   0  1.234g 100m  12.0m S  25.0   0.6   1:23.45 crimson-osd

top - 00:00:05 up 2 days,  3:10,  0 users,  load average: 6.06, 7.09, 8.13
Tasks:   1 total,   0 running,   1 sleeping,   0 stopped,   0 zombie
%Cpu(s): 13.1 us,  3.9 sy,  0.0 ni, 82.6 id,  0.4 wa
MiB Mem : 376023.2 total, 333174.8 free,  38078.1 used

  PID USER      PR  NI    VIRT    RES    SHR S  %CPU  %MEM     TIME+ COMMAND
12345 ceph      20   0  1.234g 200m  12.0m S  35.0   0.8   1:24.50 crimson-osd
"""

# job_start as written by fio: epoch milliseconds at 2026-12-17 14:32:00.400 UTC
# two snapshots above (14:32:01 and 14:32:02) are 0.6 s and 1.6 s after the start of the job.
_JOB_START_MS = 1797517920400

# job_start as written by fio: epoch milliseconds at 2026-12-17 23:59:50.000 UTC
_MIDNIGHT_JOB_START_MS = 1797551990000

_DATAFRAME_COLUMNS = ["timestamp_sec", "cpu_percent", "res_kib"]


def _make_top_dir(base: Path, files: dict[str, str]) -> None:
    """Create a 'top' subdirectory containing the given {filename: content} files."""
    top_dir = base / "top"
    top_dir.mkdir()
    for name, content in files.items():
        (top_dir / name).write_text(content)


# ---------------------------------------------------------------------------
# Output format
# ---------------------------------------------------------------------------

_EXPECTED_POINT_KEYS = {"timestamp_sec", "cpu_percent", "res_kib"}


class TestTopResourceOverTimeFormat:
    """Test that the time-series output has the agreed shape."""

    def test_each_point_has_expected_keys(self) -> None:
        """Every point contains timestamp_sec, cpu_percent and res_kib."""
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            file_path = base / "json_output.0"
            file_path.touch()
            _make_top_dir(base, {"12345_osd_top.out": SINGLE_PID_TWO_SNAPSHOTS})

            with mock.patch(
                "post_processing.run_results.resources.top_resource_over_time.os.cpu_count", return_value=_CPU_COUNT
            ):
                timeseries = TopResourceOverTime(file_path).get_timeseries(_JOB_START_MS)

        assert len(timeseries) == 2, f"Expected one point per top snapshot, got {len(timeseries)}"
        for point in timeseries:
            assert set(point) == _EXPECTED_POINT_KEYS, f"Unexpected keys in point: {sorted(point)}"

    def test_output_is_json_serialisable(self) -> None:
        """Timeseries survives JSON encode/decode."""
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            file_path = base / "json_output.0"
            file_path.touch()
            _make_top_dir(base, {"12345_osd_top.out": SINGLE_PID_TWO_SNAPSHOTS})

            with mock.patch(
                "post_processing.run_results.resources.top_resource_over_time.os.cpu_count", return_value=_CPU_COUNT
            ):
                timeseries = TopResourceOverTime(file_path).get_timeseries(_JOB_START_MS)

        decoded = json.loads(json.dumps(timeseries, sort_keys=True))
        assert decoded == timeseries, f"Timeseries changed after JSON encode/decode: {timeseries} -> {decoded}"

    def test_timestamps_are_elapsed_seconds_from_job_start(self) -> None:
        """Each point's timestamp_sec is the seconds from job_start to its 'top -' header time."""
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            file_path = base / "json_output.0"
            file_path.touch()
            _make_top_dir(base, {"12345_osd_top.out": SINGLE_PID_TWO_SNAPSHOTS})

            with mock.patch(
                "post_processing.run_results.resources.top_resource_over_time.os.cpu_count", return_value=_CPU_COUNT
            ):
                timeseries = TopResourceOverTime(file_path).get_timeseries(_JOB_START_MS)

        timestamps = [point["timestamp_sec"] for point in timeseries]
        assert timestamps == [0.6, 1.6], f"Expected elapsed seconds from job_start of [0.6, 1.6], got {timestamps}"


# ---------------------------------------------------------------------------
# Output content
# ---------------------------------------------------------------------------


class TestTopResourceOverTimeContent:
    """Test that the timeseries results for correctness"""

    def test_res_is_reported_per_snapshot(self) -> None:
        """RES has expected values per timestamp"""
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            file_path = base / "json_output.0"
            file_path.touch()
            _make_top_dir(base, {"12345_osd_top.out": SINGLE_PID_TWO_SNAPSHOTS})

            with mock.patch(
                "post_processing.run_results.resources.top_resource_over_time.os.cpu_count", return_value=_CPU_COUNT
            ):
                timeseries = TopResourceOverTime(file_path).get_timeseries(_JOB_START_MS)

        res_values = [point["res_kib"] for point in timeseries]
        assert res_values == [
            (100 * 1024),
            (200 * 1024),
        ], f"Expected per-snapshot RES values of [102400, 204800], got {res_values}"

    def test_cpu_is_reported_per_snapshot(self) -> None:
        """CPU has expected values per timestamp"""
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            file_path = base / "json_output.0"
            file_path.touch()
            _make_top_dir(base, {"12345_osd_top.out": SINGLE_PID_TWO_SNAPSHOTS})

            with mock.patch(
                "post_processing.run_results.resources.top_resource_over_time.os.cpu_count", return_value=_CPU_COUNT
            ):
                timeseries = TopResourceOverTime(file_path).get_timeseries(_JOB_START_MS)

        cpu_values = [point["cpu_percent"] for point in timeseries]
        assert cpu_values == [
            (25.0 / _CPU_COUNT),
            (35.0 / _CPU_COUNT),
        ], f"Expected [6.25, 8.75], got {cpu_values}"

    def test_result_sorted(self) -> None:
        """Result is sorted by timestamp_sec regardless of snapshot order in input files"""
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            file_path = base / "json_output.0"
            file_path.touch()
            _make_top_dir(base, {"12345_osd_top.out": SINGLE_PID_REVERSED_SNAPSHOTS})

            with mock.patch(
                "post_processing.run_results.resources.top_resource_over_time.os.cpu_count", return_value=_CPU_COUNT
            ):
                timeseries = TopResourceOverTime(file_path).get_timeseries(_JOB_START_MS)

        timestamps = [point["timestamp_sec"] for point in timeseries]

        assert timestamps == [
            0.6,
            1.6,
        ], "Timestamps are not in chronological order"


# ---------------------------------------------------------------------------
# Multi-File testing
# ---------------------------------------------------------------------------


class TestTopResourceOverTimeMultiFileHandling:
    """Test aggregation across multiple PID files in top/ directory."""

    def test_multiple_files_aggregate_res_correctly(self) -> None:
        """RES values from multiple PID files at the same timestamp are summed"""
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            file_path = base / "json_output.0"
            file_path.touch()
            _make_top_dir(
                base,
                {
                    "12345_osd_top.out": SINGLE_PID_TWO_SNAPSHOTS,
                    "67890_osd_top.out": SINGLE_PID_TWO_SNAPSHOTS,
                },
            )

            with mock.patch(
                "post_processing.run_results.resources.top_resource_over_time.os.cpu_count", return_value=_CPU_COUNT
            ):
                timeseries = TopResourceOverTime(file_path).get_timeseries(_JOB_START_MS)

        res_values = [point["res_kib"] for point in timeseries]
        assert res_values == [
            (100 * 1024) * 2,
            (200 * 1024) * 2,
        ], f"Expected per-snapshot RES values of [204800, 409600], got {res_values}"

    def test_multiple_files_aggregate_cpu_correctly(self) -> None:
        """CPU values from multiple PID files at the same timestamp are summed"""
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            file_path = base / "json_output.0"
            file_path.touch()
            _make_top_dir(
                base,
                {
                    "12345_osd_top.out": SINGLE_PID_TWO_SNAPSHOTS,
                    "67890_osd_top.out": SINGLE_PID_TWO_SNAPSHOTS,
                },
            )

            with mock.patch(
                "post_processing.run_results.resources.top_resource_over_time.os.cpu_count", return_value=_CPU_COUNT
            ):
                timeseries = TopResourceOverTime(file_path).get_timeseries(_JOB_START_MS)

        cpu_values = [point["cpu_percent"] for point in timeseries]
        assert cpu_values == [
            (25.0 / _CPU_COUNT) * 2,
            (35.0 / _CPU_COUNT) * 2,
        ], f"Expected per-snapshot CPU values of [12.5, 17.5], got {cpu_values}"

    def test_multiple_files_aggregate_correctly_across_midnight(self) -> None:
        """Snapshots from multiple PID files that cross midnight map to identical timestamps and sum."""
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            file_path = base / "json_output.0"
            file_path.touch()
            _make_top_dir(
                base,
                {
                    "12345_osd_top.out": SINGLE_PID_MIDNIGHT_SNAPSHOTS,
                    "67890_osd_top.out": SINGLE_PID_MIDNIGHT_SNAPSHOTS,
                },
            )

            with mock.patch(
                "post_processing.run_results.resources.top_resource_over_time.os.cpu_count", return_value=_CPU_COUNT
            ):
                timeseries = TopResourceOverTime(file_path).get_timeseries(_MIDNIGHT_JOB_START_MS)

        timestamps = [point["timestamp_sec"] for point in timeseries]
        res_values = [point["res_kib"] for point in timeseries]

        assert timestamps == [5.0, 15.0], f"Expected [5.0, 15.0], got {timestamps}"
        assert res_values == [
            (100 * 1024) * 2,
            (200 * 1024) * 2,
        ], f"Expected per-snapshot RES values of [204800, 409600], got {res_values}"


# ---------------------------------------------------------------------------
# Timestamp conversion
# ---------------------------------------------------------------------------


class TestTopResourceOverTimeTimestampConversion:
    """Test conversion of top's HH:MM:SS timestamps into seconds elapsed from the FIO start."""

    def test_elapsed_seconds_after_fio_start(self) -> None:
        """A top time after job_start gives positive elapsed seconds, including job_start's milliseconds."""
        # job_start is 14:32:00.400, so 14:32:02 is 1.6 s later
        elapsed = TopResourceOverTime._elapsed_seconds_from_fio_start("14:32:02", _JOB_START_MS)

        assert elapsed == 1.6, f"Expected 1.6 s after the FIO start, got {elapsed}"

    def test_elapsed_seconds_before_fio_start(self) -> None:
        """A top time before job_start gives negative elapsed seconds and is not clamped."""
        # job_start is 14:32:00.400, so 14:31:59 is 1.4 s earlier
        elapsed = TopResourceOverTime._elapsed_seconds_from_fio_start("14:31:59", _JOB_START_MS)

        assert elapsed == -1.4, f"Expected -1.4 s (before the FIO start), got {elapsed}"

    def test_timeseries_spans_midnight_calculates_positive_elapsed_seconds(self) -> None:
        """Snapshots crossing midnight produce strictly increasing positive elapsed seconds."""
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            file_path = base / "json_output.0"
            file_path.touch()
            _make_top_dir(base, {"12345_osd_top.out": SINGLE_PID_MIDNIGHT_SNAPSHOTS})

            with mock.patch(
                "post_processing.run_results.resources.top_resource_over_time.os.cpu_count", return_value=_CPU_COUNT
            ):
                timeseries = TopResourceOverTime(file_path).get_timeseries(_MIDNIGHT_JOB_START_MS)

        timestamps = [point["timestamp_sec"] for point in timeseries]
        assert timestamps == [5.0, 15.0], f"Expected timestamps of [5.0, 15.0], got {timestamps}"

    def test_elapsed_seconds_empty_timestamp(self) -> None:
        """An empty timestamp, as produced for a 'top -' header with no time, raises ValueError."""
        with pytest.raises(ValueError, match="Invalid top timestamp"):
            TopResourceOverTime._elapsed_seconds_from_fio_start("", _JOB_START_MS)

    @pytest.mark.parametrize(
        "timestamp",
        [
            pytest.param("14:32", id="too_few_fields"),
            pytest.param("14:32:01:05", id="too_many_fields"),
            pytest.param("ab:cd:ef", id="not_numbers"),
        ],
    )
    def test_elapsed_seconds_malformed_timestamp(self, timestamp: str) -> None:
        """A timestamp that is not HH:MM:SS raises ValueError."""
        with pytest.raises(ValueError, match="Invalid top timestamp"):
            TopResourceOverTime._elapsed_seconds_from_fio_start(timestamp, _JOB_START_MS)

    def test_snapshot_with_malformed_timestamp_is_skipped(self) -> None:
        """A snapshot whose 'top -' header has no time is skipped; the valid snapshot is unchanged."""
        top_output = """\
top -
Tasks:   1 total,   0 running,   1 sleeping,   0 stopped,   0 zombie
%Cpu(s): 12.3 us,  4.1 sy,  0.0 ni, 83.2 id,  0.3 wa
MiB Mem : 376023.2 total, 333174.8 free,  38078.1 used

  PID USER      PR  NI    VIRT    RES    SHR S  %CPU  %MEM     TIME+ COMMAND
12345 ceph      20   0  1.234g  50m  12.0m S  10.0   0.3   1:23.45 crimson-osd

top - 14:32:02 up 2 days,  3:10,  0 users,  load average: 6.06, 7.09, 8.13
Tasks:   1 total,   0 running,   1 sleeping,   0 stopped,   0 zombie
%Cpu(s): 13.1 us,  3.9 sy,  0.0 ni, 82.6 id,  0.4 wa
MiB Mem : 376023.2 total, 333174.8 free,  38078.1 used

  PID USER      PR  NI    VIRT    RES    SHR S  %CPU  %MEM     TIME+ COMMAND
12345 ceph      20   0  1.234g 200m  12.0m S  35.0   0.8   1:24.50 crimson-osd
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            file_path = base / "json_output.0"
            file_path.touch()
            _make_top_dir(base, {"12345_osd_top.out": top_output})

            with mock.patch(
                "post_processing.run_results.resources.top_resource_over_time.os.cpu_count", return_value=_CPU_COUNT
            ):
                timeseries = TopResourceOverTime(file_path).get_timeseries(_JOB_START_MS)

        assert timeseries == [
            {"timestamp_sec": 1.6, "cpu_percent": 35.0 / _CPU_COUNT, "res_kib": 200 * 1024}
        ], f"Expected only the valid snapshot, got {timeseries}"

    def test_row_with_malformed_res_is_skipped_without_raising(self) -> None:
        """A row with an unconvertible RES is skipped; the valid row is not."""
        # Only the first row is valid: CPU 20.0, RES 100m. The second row's RES (12X) cannot be converted.
        # With cpu_count=4: CPU = 20.0 / 4 = 5.0. RES: 100m = 100 * 1024 = 102400.0 KiB
        top_output = """\
top - 14:32:01 up 2 days,  3:10,  0 users,  load average: 6.06, 7.09, 8.13
Tasks:   2 total,   0 running,   2 sleeping,   0 stopped,   0 zombie
%Cpu(s): 12.3 us,  4.1 sy,  0.0 ni, 83.2 id,  0.3 wa
MiB Mem : 376023.2 total, 333174.8 free,  38078.1 used

  PID USER      PR  NI    VIRT    RES    SHR S  %CPU  %MEM     TIME+ COMMAND
 1001 ceph      20   0  1.0g  100m  10m  S  20.0   0.4   0:10.00 reactor-0
 1002 ceph      20   0  1.0g  12X   10m  S  40.0   0.2   0:05.00 reactor-1
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            file_path = base / "json_output.0"
            file_path.touch()
            _make_top_dir(base, {"12345_osd_top.out": top_output})

            with mock.patch(
                "post_processing.run_results.resources.top_resource_over_time.os.cpu_count", return_value=_CPU_COUNT
            ):
                timeseries = TopResourceOverTime(file_path).get_timeseries(_JOB_START_MS)

        assert timeseries == [
            {"timestamp_sec": 0.6, "cpu_percent": 20.0 / _CPU_COUNT, "res_kib": 100 * 1024}
        ], f"Expected only the valid row to contribute, got {timeseries}"

    def test_row_with_unparseable_cpu_is_skipped_without_raising(self) -> None:
        """A row with a non-numeric CPU is skipped"""
        # Only the first row is valid: CPU 20.0, RES 100m. The second row has a valid RES but its CPU is N/A.
        # With cpu_count=4: CPU = 20.0 / 4 = 5.0. RES: 100m = 100 * 1024 = 102400.0 KiB
        top_output = """\
top - 14:32:01 up 2 days,  3:10,  0 users,  load average: 6.06, 7.09, 8.13
Tasks:   2 total,   0 running,   2 sleeping,   0 stopped,   0 zombie
%Cpu(s): 12.3 us,  4.1 sy,  0.0 ni, 83.2 id,  0.3 wa
MiB Mem : 376023.2 total, 333174.8 free,  38078.1 used

  PID USER      PR  NI    VIRT    RES    SHR S  %CPU  %MEM     TIME+ COMMAND
 1001 ceph      20   0  1.0g  100m  10m  S  20.0   0.4   0:10.00 reactor-0
 1002 ceph      20   0  1.0g  300m  10m  S  N/A    0.2   0:05.00 reactor-1
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            file_path = base / "json_output.0"
            file_path.touch()
            _make_top_dir(base, {"12345_osd_top.out": top_output})

            with mock.patch(
                "post_processing.run_results.resources.top_resource_over_time.os.cpu_count", return_value=_CPU_COUNT
            ):
                timeseries = TopResourceOverTime(file_path).get_timeseries(_JOB_START_MS)

        assert timeseries == [
            {"timestamp_sec": 0.6, "cpu_percent": 20.0 / _CPU_COUNT, "res_kib": 100 * 1024}
        ], f"Expected only the valid row to contribute, got {timeseries}"

    def test_snapshot_with_only_malformed_rows_gives_no_data_point(self) -> None:
        """A snapshot whose rows are all malformed is dropped, and the snapshots either side of it are unaffected."""
        # The middle snapshot (14:32:02) has one row with a bad RES and one with a bad CPU, so it has no valid rows.
        top_output = """\
top - 14:32:01 up 2 days,  3:10,  0 users,  load average: 6.06, 7.09, 8.13
%Cpu(s): 12.3 us,  4.1 sy,  0.0 ni, 83.2 id,  0.3 wa

  PID USER      PR  NI    VIRT    RES    SHR S  %CPU  %MEM     TIME+ COMMAND
 1001 ceph      20   0  1.0g  100m  10m  S  20.0   0.4   0:10.00 reactor-0

top - 14:32:02 up 2 days,  3:10,  0 users,  load average: 6.06, 7.09, 8.13
%Cpu(s): 12.3 us,  4.1 sy,  0.0 ni, 83.2 id,  0.3 wa

  PID USER      PR  NI    VIRT    RES    SHR S  %CPU  %MEM     TIME+ COMMAND
 1001 ceph      20   0  1.0g  12X   10m  S  20.0   0.4   0:10.00 reactor-0
 1002 ceph      20   0  1.0g  300m  10m  S  N/A    0.2   0:05.00 reactor-1

top - 14:32:03 up 2 days,  3:10,  0 users,  load average: 6.06, 7.09, 8.13
%Cpu(s): 12.3 us,  4.1 sy,  0.0 ni, 83.2 id,  0.3 wa

  PID USER      PR  NI    VIRT    RES    SHR S  %CPU  %MEM     TIME+ COMMAND
 1001 ceph      20   0  1.0g  200m  10m  S  40.0   0.4   0:10.00 reactor-0
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            file_path = base / "json_output.0"
            file_path.touch()
            _make_top_dir(base, {"12345_osd_top.out": top_output})

            with mock.patch(
                "post_processing.run_results.resources.top_resource_over_time.os.cpu_count", return_value=_CPU_COUNT
            ):
                timeseries = TopResourceOverTime(file_path).get_timeseries(_JOB_START_MS)

        assert timeseries == [
            {"timestamp_sec": 0.6, "cpu_percent": 20.0 / _CPU_COUNT, "res_kib": 100 * 1024},
            {"timestamp_sec": 2.6, "cpu_percent": 40.0 / _CPU_COUNT, "res_kib": 200 * 1024},
        ], f"Expected the all-malformed snapshot to give no point, got {timeseries}"


# ---------------------------------------------------------------------------
# DataFrame conversion
# ---------------------------------------------------------------------------


class TestTopResourceOverTimeDataFrame:
    """Test conversion of timeseries data to pandas DataFrame.

    get_timeseries_dataframe is a static method, so these tests pass hand-built points directly
    rather than going through get_timeseries and the top-file parser.
    """

    def test_get_timeseries_dataframe_contains_given_values(self) -> None:
        """Each point becomes one row, with the expected columns and exact values."""
        points: list[TopTimeSeriesDataPoint] = [
            {"timestamp_sec": 0.6, "cpu_percent": 6.25, "res_kib": 102400.0},
            {"timestamp_sec": 1.6, "cpu_percent": 8.75, "res_kib": 204800.0},
        ]

        df = TopResourceOverTime.get_timeseries_dataframe(points)

        assert isinstance(df, pd.DataFrame)
        assert list(df.columns) == _DATAFRAME_COLUMNS, f"Unexpected columns: {list(df.columns)}"
        assert len(df) == 2, f"Expected one row per point, got {len(df)}"
        assert df["timestamp_sec"].tolist() == [0.6, 1.6], f"Unexpected timestamp_sec: {df['timestamp_sec'].tolist()}"
        assert df["cpu_percent"].tolist() == [6.25, 8.75], f"Unexpected cpu_percent: {df['cpu_percent'].tolist()}"
        assert df["res_kib"].tolist() == [102400.0, 204800.0], f"Unexpected res_kib: {df['res_kib'].tolist()}"

    def test_get_timeseries_dataframe_single_point(self) -> None:
        """A single point produces a one-row DataFrame."""
        points: list[TopTimeSeriesDataPoint] = [{"timestamp_sec": -0.4, "cpu_percent": 1.5, "res_kib": 2048.0}]

        df = TopResourceOverTime.get_timeseries_dataframe(points)

        assert list(df.columns) == _DATAFRAME_COLUMNS, f"Unexpected columns: {list(df.columns)}"
        assert df.iloc[0].tolist() == [-0.4, 1.5, 2048.0], f"Unexpected row: {df.iloc[0].tolist()}"
        assert len(df) == 1, f"Expected a single row, got {len(df)}"

    def test_get_timeseries_dataframe_columns_are_float64(self) -> None:
        """All columns are float64 so downstream plotting can do numeric work on them."""
        points: list[TopTimeSeriesDataPoint] = [{"timestamp_sec": 0.6, "cpu_percent": 6.25, "res_kib": 102400.0}]

        df = TopResourceOverTime.get_timeseries_dataframe(points)

        assert {column: str(dtype) for column, dtype in df.dtypes.items()} == {
            "timestamp_sec": "float64",
            "cpu_percent": "float64",
            "res_kib": "float64",
        }, f"Unexpected dtypes: {df.dtypes.to_dict()}"

    def test_get_timeseries_dataframe_empty_returns_structured_empty_df(self) -> None:
        """Empty timeseries returns an empty DataFrame with the correct schema."""
        df = TopResourceOverTime.get_timeseries_dataframe([])

        assert isinstance(df, pd.DataFrame)
        assert df.empty, f"Expected an empty DataFrame, got {len(df)} rows"
        assert list(df.columns) == _DATAFRAME_COLUMNS, f"Unexpected columns: {list(df.columns)}"
