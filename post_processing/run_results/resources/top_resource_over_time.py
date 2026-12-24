"""Process Linux top batch-mode output files into time-series data points."""

import os
from logging import Logger, getLogger
from pathlib import Path
from typing import Optional

import pandas as pd

from post_processing.post_processing_types import TopTimeSeriesDataPoint
from post_processing.run_results.resources.top_resource import TopResource

log: Logger = getLogger("cbt.formatter")

_MILLISECONDS_PER_DAY: int = 24 * 60 * 60 * 1000


class TopResourceOverTime(TopResource):
    """
    Processes resource usage from Linux top batch-mode output files over time

    Extends TopResource to produce per-timestamp data points aggregating CPU and memory
    across all monitored PIDs

    CPU Aggregation:
        - Per snapshot: sum all thread %CPU values, divide by CPU count
        - Across files: sum per-file snapshot values

    Memory Aggregation:
        - Per snapshot: average RES across all thread rows of that PID file. With top's default ``-H``
          every thread row repeats its process's RES, so this approximates that one process's RES
        - Across files: sum the per-file values at the same timestamp. This is the combined RES of the
          monitored PIDs. Shared pages are counted once per process, so it is not total system memory

    This differs from TopResource, whose memory is a single average RES per thread over all threads,
    snapshots and files. The two are not comparable.
    """

    @staticmethod
    def _timestamp_to_time_of_day_ms(timestamp: str) -> int:
        """Convert a top HH:MM:SS timestamp into milliseconds of the day.

        Args:
            timestamp: The HH:MM:SS time from a top snapshot header

        Returns:
            Integer milliseconds from midnight

        Raises:
            ValueError: If the timestamp is not in HH:MM:SS format
        """
        try:
            hours, minutes, seconds = (int(part) for part in timestamp.split(":"))
        except ValueError as e:
            raise ValueError(f"Invalid top timestamp '{timestamp}': expected HH:MM:SS") from e

        return ((hours * 60 + minutes) * 60 + seconds) * 1000

    @classmethod
    def _elapsed_seconds_from_fio_start(cls, timestamp: str, job_start_ms: int, day_offset: int = 0) -> float:
        """Convert a top HH:MM:SS timestamp into seconds elapsed from the FIO start.

        The result is negative if the top snapshot was taken before the FIO job started. The
        calculation is done in integer milliseconds

        The time of day of job_start_ms is taken in UTC, so top is assumed to report UTC too.

        Args:
            timestamp: The HH:MM:SS time from a top snapshot header
            job_start_ms: The FIO job start, in milliseconds since the epoch
            day_offset: Number of 24-hour days to offset snapshot time by due to midnight rollovers

        Returns:
            Seconds elapsed from the FIO start to the top snapshot

        Raises:
            ValueError: If the timestamp is not in HH:MM:SS format
        """
        top_time_of_day_ms: int = cls._timestamp_to_time_of_day_ms(timestamp)
        fio_start_time_of_day_ms: int = job_start_ms % _MILLISECONDS_PER_DAY
        total_top_ms: int = top_time_of_day_ms + (day_offset * _MILLISECONDS_PER_DAY)

        return (total_top_ms - fio_start_time_of_day_ms) / 1000

    def _accumulate_file_snapshots(
        self,
        top_file: Path,
        job_start_ms: int,
        cpu_count: int,
        points: dict[float, TopTimeSeriesDataPoint],
    ) -> None:
        """Parse and accumulate snapshots from a single top file into points dict."""
        fio_start_tod_ms: int = job_start_ms % _MILLISECONDS_PER_DAY
        day_offset: int = 0
        prev_tod_ms: Optional[int] = None

        for snapshot in self._parse_top_file_snapshots(top_file):
            try:
                current_tod_ms: int = self._timestamp_to_time_of_day_ms(snapshot.timestamp)
            except ValueError as e:
                log.warning("Skipping top snapshot in %s: %s", top_file.name, e)
                continue

            if prev_tod_ms is None:
                diff = current_tod_ms - fio_start_tod_ms
                if diff < -(_MILLISECONDS_PER_DAY // 2):
                    day_offset = 1
                elif diff > (_MILLISECONDS_PER_DAY // 2):
                    day_offset = -1
            elif (prev_tod_ms - current_tod_ms) > (_MILLISECONDS_PER_DAY // 2):
                day_offset += 1

            prev_tod_ms = current_tod_ms

            timestamp_sec: float = self._elapsed_seconds_from_fio_start(
                snapshot.timestamp, job_start_ms, day_offset=day_offset
            )

            file_cpu_percent: float = sum(snapshot.cpu_samples) / cpu_count  # Normalise %CPU to system capacity
            file_mean_res_kib: float = (
                sum(snapshot.mem_samples) / len(snapshot.mem_samples) if snapshot.mem_samples else 0.0
            )

            if timestamp_sec not in points:
                points[timestamp_sec] = {
                    "timestamp_sec": timestamp_sec,
                    "cpu_percent": file_cpu_percent,
                    "res_kib": file_mean_res_kib,
                }
            else:
                points[timestamp_sec]["cpu_percent"] += file_cpu_percent
                points[timestamp_sec]["res_kib"] += file_mean_res_kib

    def get_timeseries(self, job_start_ms: int) -> list[TopTimeSeriesDataPoint]:
        """Aggregate per-timestamp CPU and memory across all monitored PID files.

        Parse all files in the top/ directory and produces one data point per unique timestamp
        When multiple PID files have snapshots at the same timestamp, CPU and memory values are summed.
        The summed memory is the combined RES of the monitored PIDs (do not confuse with total system memory)

        Each top timestamp is converted into seconds elapsed from the FIO start. A snapshot whose
        timestamp cannot be converted is skipped with a warning.

        Args:
            job_start_ms: The FIO job start, in milliseconds since the epoch

        Returns:
            List of TopTimeSeriesDataPoint sorted chronologically by timestamp_sec.
        """
        top_files = [f for f in self._resource_file_path.iterdir() if f.is_file()]
        cpu_count: int = os.cpu_count() or 1

        points: dict[float, TopTimeSeriesDataPoint] = {}

        for top_file in top_files:
            self._accumulate_file_snapshots(top_file, job_start_ms, cpu_count, points)

        result: list[TopTimeSeriesDataPoint] = list(points.values())
        result.sort(key=lambda p: p["timestamp_sec"])
        return result

    @staticmethod
    def get_timeseries_dataframe(points: list[TopTimeSeriesDataPoint]) -> pd.DataFrame:
        """
        Convert a list of TopTimeSeriesDataPoint dicts to a pandas DataFrame.

        Args:
            points: List of TopTimeSeriesDataPoint dicts

        Returns:
            DataFrame with columns ['timestamp_sec', 'cpu_percent', 'res_kib']
        """
        if not points:
            return pd.DataFrame(columns=["timestamp_sec", "cpu_percent", "res_kib"])
        return pd.DataFrame(points)
