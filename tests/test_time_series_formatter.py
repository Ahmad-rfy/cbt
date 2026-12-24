"""
Unit tests for the time-series parser module.
"""

# pyright: strict, reportPrivateUsage=false
# pylint: disable=protected-access

import unittest

import pandas as pd

from post_processing.parsers.fio_time_series_parser import FIOTimeSeriesParser


class TestFIOTimeSeriesParser(unittest.TestCase):
    """Test cases for FIOTimeSeriesParser class"""

    def setUp(self) -> None:
        """Set up test fixtures"""
        self.formatter = FIOTimeSeriesParser(
            archive_directory="/tmp/test", benchmark="fio", operation="randread", blocksize="4k", numjobs="1"
        )

    def test_format_with_all_metrics(self) -> None:
        """Test formatting with all metrics present"""
        # Create sample DataFrames
        iops_df = pd.DataFrame({"timestamp_sec": [1.0, 2.0, 3.0], "iops": [1000.0, 1100.0, 1050.0]})

        bandwidth_df = pd.DataFrame(
            {
                "timestamp_sec": [1.0, 2.0, 3.0],
                "bandwidth_bytes": [4096000.0, 4505600.0, 4300800.0],
            }
        )

        mean_latency_df = pd.DataFrame({"timestamp_sec": [1.0, 2.0, 3.0], "latency_ms": [2.5, 2.3, 2.4]})

        max_latency_df = pd.DataFrame({"timestamp_sec": [1.0, 2.0, 3.0], "latency_ms": [10.0, 9.5, 9.8]})

        p50_latency_df = pd.DataFrame({"timestamp_sec": [1.0, 2.0, 3.0], "latency_ms": [2.0, 1.9, 2.1]})

        p95_latency_df = pd.DataFrame({"timestamp_sec": [1.0, 2.0, 3.0], "latency_ms": [5.0, 4.8, 4.9]})

        p99_latency_df = pd.DataFrame({"timestamp_sec": [1.0, 2.0, 3.0], "latency_ms": [8.0, 7.5, 7.8]})

        dataframes = {
            "iops": iops_df,
            "bandwidth": bandwidth_df,
            "mean_latency": mean_latency_df,
            "max_latency": max_latency_df,
            "p50_latency": p50_latency_df,
            "p95_latency": p95_latency_df,
            "p99_latency": p99_latency_df,
        }
        result = self.formatter._format_time_series(
            dataframes=dataframes,
            num_volumes=2,
            log_avg_msec=1000,
        )

        self.assertIsNotNone(result)
        assert result is not None  # Type narrowing

        # Check metadata
        self.assertEqual(result["benchmark"], "fio")
        self.assertEqual(result["operation"], "randread")
        self.assertEqual(result["blocksize"], "4k")
        self.assertEqual(result["numjobs"], "1")
        self.assertEqual(result["metadata"]["num_volumes"], 2)
        self.assertEqual(result["metadata"]["log_avg_msec"], 1000)
        self.assertAlmostEqual(result["metadata"]["duration_seconds"], 2.0, places=1)

        # Check timeseries data
        self.assertEqual(len(result["timeseries"]), 3)

        # Check first data point
        point = result["timeseries"][0]
        self.assertAlmostEqual(point["timestamp_sec"], 1.0, places=1)
        self.assertAlmostEqual(point["iops"], 1000.0, places=1)
        self.assertAlmostEqual(point["bandwidth_bytes"], 4096000.0, places=1)
        self.assertAlmostEqual(point["mean_latency_ms"], 2.5, places=2)
        self.assertAlmostEqual(point["max_latency_ms"], 10.0, places=2)
        self.assertAlmostEqual(point["p50_latency_ms"], 2.0, places=2)
        self.assertAlmostEqual(point["p95_latency_ms"], 5.0, places=2)
        self.assertAlmostEqual(point["p99_latency_ms"], 8.0, places=2)

    def test_format_with_only_iops(self) -> None:
        """Test formatting with only IOPS data"""
        iops_df = pd.DataFrame({"timestamp_sec": [1.0, 2.0], "iops": [1000.0, 1100.0]})

        dataframes = {
            "iops": iops_df,
            "bandwidth": None,
            "mean_latency": None,
            "max_latency": None,
            "p50_latency": None,
            "p95_latency": None,
            "p99_latency": None,
        }
        result = self.formatter._format_time_series(
            dataframes=dataframes,
            num_volumes=1,
            log_avg_msec=1000,
        )

        self.assertIsNotNone(result)
        assert result is not None

        self.assertEqual(len(result["timeseries"]), 2)

        # Check that missing metrics are filled with 0
        point = result["timeseries"][0]
        self.assertAlmostEqual(point["iops"], 1000.0, places=1)
        self.assertAlmostEqual(point["bandwidth_bytes"], 0.0, places=1)
        self.assertAlmostEqual(point["mean_latency_ms"], 0.0, places=2)

    def test_format_with_only_latency(self) -> None:
        """
        Test formatting with only latency data.

        When there are no throughput metrics at all, the data is returned as-is
        with IOPS/bandwidth filled as 0. This is an edge case that shouldn't
        occur in normal FIO runs (which always produce IOPS/bandwidth logs).
        """
        mean_latency_df = pd.DataFrame({"timestamp_sec": [1.0, 2.0], "latency_ms": [2.5, 2.3]})

        dataframes = {
            "iops": None,
            "bandwidth": None,
            "mean_latency": mean_latency_df,
            "max_latency": None,
            "p50_latency": None,
            "p95_latency": None,
            "p99_latency": None,
        }
        result = self.formatter._format_time_series(
            dataframes=dataframes,
            num_volumes=1,
            log_avg_msec=1000,
        )

        self.assertIsNotNone(result)
        assert result is not None

        self.assertEqual(len(result["timeseries"]), 2)

        # Check that IOPS/BW are filled with 0 (edge case behavior)
        point = result["timeseries"][0]
        self.assertAlmostEqual(point["iops"], 0.0, places=1)
        self.assertAlmostEqual(point["bandwidth_bytes"], 0.0, places=1)
        self.assertAlmostEqual(point["mean_latency_ms"], 2.5, places=2)

    def test_format_with_misaligned_timestamps(self) -> None:
        """
        Test formatting with different timestamps in different metrics.

        With the zero-throughput filtering, timestamps that have zero values
        for ALL throughput metrics (IOPS and bandwidth) are removed.
        """
        iops_df = pd.DataFrame({"timestamp_sec": [1.0, 2.0, 3.0], "iops": [1000.0, 1100.0, 1050.0]})

        # Bandwidth has different timestamps
        bandwidth_df = pd.DataFrame(
            {"timestamp_sec": [1.5, 2.5, 3.5], "bandwidth_bytes": [4096000.0, 4505600.0, 4300800.0]}
        )

        dataframes = {
            "iops": iops_df,
            "bandwidth": bandwidth_df,
            "mean_latency": None,
            "max_latency": None,
            "p50_latency": None,
            "p95_latency": None,
            "p99_latency": None,
        }
        result = self.formatter._format_time_series(
            dataframes=dataframes,
            num_volumes=1,
            log_avg_msec=1000,
        )

        self.assertIsNotNone(result)
        assert result is not None

        # Should have 6 timestamps (all have at least one throughput metric)
        self.assertEqual(len(result["timeseries"]), 6)

        # Verify no timestamps have BOTH IOPS and bandwidth as zero
        for point in result["timeseries"]:
            has_throughput = point["iops"] > 0 or point["bandwidth_bytes"] > 0
            self.assertTrue(has_throughput, f"Timestamp {point['timestamp_sec']} has zero throughput")

        # Check specific points
        # First point should have IOPS but no bandwidth
        point = result["timeseries"][0]
        self.assertAlmostEqual(point["timestamp_sec"], 1.0, places=1)
        self.assertAlmostEqual(point["iops"], 1000.0, places=1)
        self.assertAlmostEqual(point["bandwidth_bytes"], 0.0, places=1)

    def test_format_filters_zero_throughput_timestamps(self) -> None:
        """
        Test that timestamps with zero throughput are filtered out.

        This test simulates the real-world scenario where IOPS/bandwidth logs
        and latency logs have different timestamps due to FIO's logging behavior.
        The parser should only keep timestamps that have actual throughput data.
        """
        # IOPS data at specific timestamps (simulating _iops.log)
        iops_df = pd.DataFrame({"timestamp_sec": [0.999, 1.999, 2.999, 3.999], "iops": [670.0, 675.0, 680.0, 549.0]})

        # Latency data at different timestamps (simulating _clat.log)
        mean_latency_df = pd.DataFrame(
            {"timestamp_sec": [1.009, 2.001, 3.000, 4.000], "latency_ms": [23.97, 23.22, 23.54, 28.04]}
        )

        dataframes = {
            "iops": iops_df,
            "bandwidth": None,
            "mean_latency": mean_latency_df,
            "max_latency": None,
            "p50_latency": None,
            "p95_latency": None,
            "p99_latency": None,
        }

        result = self.formatter._format_time_series(
            dataframes=dataframes,
            num_volumes=1,
            log_avg_msec=1000,
        )

        self.assertIsNotNone(result)
        assert result is not None

        # Should only have 4 timestamps (from IOPS data)
        # Timestamps from latency-only data should be filtered out
        self.assertEqual(len(result["timeseries"]), 4)

        # Verify no zero IOPS values exist
        for point in result["timeseries"]:
            self.assertGreater(point["iops"], 0.0, f"Found zero IOPS at timestamp {point['timestamp_sec']}")

        # Verify we have the IOPS timestamps
        timestamps = [point["timestamp_sec"] for point in result["timeseries"]]
        self.assertIn(0.999, timestamps)
        self.assertIn(1.999, timestamps)
        self.assertIn(2.999, timestamps)
        self.assertIn(3.999, timestamps)

        # Verify latency-only timestamps are NOT present
        self.assertNotIn(1.009, timestamps)
        self.assertNotIn(2.001, timestamps)

    def test_format_with_empty_dataframes(self) -> None:
        """Test formatting with empty DataFrames"""
        empty_df = pd.DataFrame({"timestamp_sec": [], "iops": []})

        dataframes = {
            "iops": empty_df,
            "bandwidth": None,
            "mean_latency": None,
            "max_latency": None,
            "p50_latency": None,
            "p95_latency": None,
            "p99_latency": None,
        }
        result = self.formatter._format_time_series(
            dataframes=dataframes,
            num_volumes=1,
            log_avg_msec=1000,
        )

        # Should return None for empty data
        self.assertIsNone(result)

    def test_format_with_all_none(self) -> None:
        """Test formatting with all None DataFrames"""
        dataframes = {
            "iops": None,
            "bandwidth": None,
            "mean_latency": None,
            "max_latency": None,
            "p50_latency": None,
            "p95_latency": None,
            "p99_latency": None,
        }
        result = self.formatter._format_time_series(
            dataframes=dataframes,
            num_volumes=1,
            log_avg_msec=1000,
        )

        # Should return None when no data
        self.assertIsNone(result)

    def test_metadata_calculation(self) -> None:
        """Test metadata calculation with specific timestamps"""
        iops_df = pd.DataFrame({"timestamp_sec": [10.0, 20.0, 30.0], "iops": [1000.0, 1100.0, 1050.0]})

        dataframes = {
            "iops": iops_df,
            "bandwidth": None,
            "mean_latency": None,
            "max_latency": None,
            "p50_latency": None,
            "p95_latency": None,
            "p99_latency": None,
        }
        result = self.formatter._format_time_series(
            dataframes=dataframes,
            num_volumes=3,
            log_avg_msec=2000,
        )

        self.assertIsNotNone(result)
        assert result is not None

        metadata = result["metadata"]
        self.assertAlmostEqual(metadata["start_time_epoch"], 10.0, places=1)
        self.assertAlmostEqual(metadata["end_time_epoch"], 30.0, places=1)
        self.assertAlmostEqual(metadata["duration_seconds"], 20.0, places=1)
        self.assertEqual(metadata["num_volumes"], 3)
        self.assertEqual(metadata["sampling_interval_ms"], 2000)

    def test_custom_benchmark_info(self) -> None:
        """Test parser with custom benchmark information"""
        formatter = FIOTimeSeriesParser(
            archive_directory="/tmp/test", benchmark="custom_bench", operation="seqwrite", blocksize="128k", numjobs="4"
        )

        iops_df = pd.DataFrame({"timestamp_sec": [1.0, 2.0], "iops": [500.0, 550.0]})

        dataframes = {
            "iops": iops_df,
            "bandwidth": None,
            "mean_latency": None,
            "max_latency": None,
            "p50_latency": None,
            "p95_latency": None,
            "p99_latency": None,
        }
        result = formatter._format_time_series(
            dataframes=dataframes,
            num_volumes=1,
            log_avg_msec=1000,
        )

        self.assertIsNotNone(result)
        assert result is not None

        self.assertEqual(result["benchmark"], "custom_bench")
        self.assertEqual(result["operation"], "seqwrite")
        self.assertEqual(result["blocksize"], "128k")
        self.assertEqual(result["numjobs"], "4")

    def test_timeseries_sorted_by_timestamp(self) -> None:
        """Test that timeseries data is sorted by timestamp"""
        # Create unsorted data
        iops_df = pd.DataFrame({"timestamp_sec": [3.0, 1.0, 2.0], "iops": [1050.0, 1000.0, 1100.0]})

        dataframes = {
            "iops": iops_df,
            "bandwidth": None,
            "mean_latency": None,
            "max_latency": None,
            "p50_latency": None,
            "p95_latency": None,
            "p99_latency": None,
        }
        result = self.formatter._format_time_series(
            dataframes=dataframes,
            num_volumes=1,
            log_avg_msec=1000,
        )

        self.assertIsNotNone(result)
        assert result is not None

        # Check that timestamps are sorted
        timestamps = [point["timestamp_sec"] for point in result["timeseries"]]
        self.assertEqual(timestamps, sorted(timestamps))

        # Check that values match sorted order
        self.assertAlmostEqual(result["timeseries"][0]["iops"], 1000.0, places=1)
        self.assertAlmostEqual(result["timeseries"][1]["iops"], 1100.0, places=1)
        self.assertAlmostEqual(result["timeseries"][2]["iops"], 1050.0, places=1)

    def test_process_includes_res_kib_from_res_df(self) -> None:
        """Top data passed as res_df comes out as res_kib on the timestamps top sampled, None elsewhere"""
        formatter = FIOTimeSeriesParser(
            archive_directory="/tmp/test",
            benchmark="fio",
            operation="randread",
            blocksize="4k",
            numjobs="1",
            iops_df=pd.DataFrame({"timestamp_sec": [1.0, 2.0, 3.0, 4.0], "iops": [1000.0, 1100.0, 1200.0, 1300.0]}),
            # top samples less often than FIO, and has the extra num_samples column the aligner produces
            res_df=pd.DataFrame({"timestamp_sec": [1.0, 4.0], "res_kib": [5000.0, 6000.0], "num_samples": [1, 1]}),
        )

        formatter.process()
        result = formatter.get_formatted_output()

        self.assertIsNotNone(result)
        assert result is not None
        self.assertEqual(
            [point["res_kib"] for point in result["timeseries"]],
            [5000.0, None, None, 6000.0],
            "res_kib should be set where top sampled and None everywhere else",
        )


class TestMergeDataframesResMetric(unittest.TestCase):
    """Test how _merge_dataframes adds the sparse res_kib metric (from the top command) to the FIO metrics"""

    def setUp(self) -> None:
        """Set up test fixtures"""
        self.formatter = FIOTimeSeriesParser(
            archive_directory="/tmp/test", benchmark="fio", operation="randread", blocksize="4k", numjobs="1"
        )

    def test_res_kib_added_aligned_on_timestamp(self) -> None:
        """res_kib is added as a column aligned on its own timestamps, and every FIO row is kept"""
        iops_df = pd.DataFrame({"timestamp_sec": [1.0, 2.0, 3.0, 4.0], "iops": [1000.0, 1100.0, 1200.0, 1300.0]})
        # top samples less often than FIO, and has the extra num_samples column the aligner produces
        res_df = pd.DataFrame({"timestamp_sec": [1.0, 4.0], "res_kib": [5000.0, 6000.0], "num_samples": [1, 1]})

        dataframes = {
            "iops": iops_df,
            "bandwidth": None,
            "mean_latency": None,
            "max_latency": None,
            "p50_latency": None,
            "p95_latency": None,
            "p99_latency": None,
            "res": res_df,
        }

        merged = self.formatter._merge_dataframes(dataframes)

        assert merged is not None
        self.assertIn("res_kib", merged.columns, "res_kib column was not added to the merged DataFrame")
        self.assertEqual(
            merged["timestamp_sec"].tolist(),
            [1.0, 2.0, 3.0, 4.0],
            "Every FIO timestamp should be kept, not only the ones with a resource sample",
        )
        self.assertEqual(merged["iops"].tolist(), [1000.0, 1100.0, 1200.0, 1300.0], "iops values were changed")
        self.assertEqual(merged["res_kib"].tolist()[0], 5000.0, "res_kib at timestamp 1.0 is wrong")
        self.assertEqual(merged["res_kib"].tolist()[3], 6000.0, "res_kib at timestamp 4.0 is wrong")

    def test_res_only_timestamps_are_dropped(self) -> None:
        """A resource sample with no FIO throughput at its timestamp (e.g. taken before the job) is dropped"""
        iops_df = pd.DataFrame({"timestamp_sec": [1.0, 2.0, 3.0], "iops": [1000.0, 1100.0, 1200.0]})
        # -2.0 is a resource sample taken before the FIO job started
        res_df = pd.DataFrame({"timestamp_sec": [-2.0, 1.0], "res_kib": [4000.0, 5000.0]})

        dataframes = {
            "iops": iops_df,
            "bandwidth": None,
            "mean_latency": None,
            "max_latency": None,
            "p50_latency": None,
            "p95_latency": None,
            "p99_latency": None,
            "res": res_df,
        }

        merged = self.formatter._merge_dataframes(dataframes)

        assert merged is not None
        self.assertEqual(
            merged["timestamp_sec"].tolist(),
            [1.0, 2.0, 3.0],
            "The resource-only timestamp -2.0 should have been dropped",
        )
        self.assertEqual(merged["res_kib"].tolist()[0], 5000.0, "res_kib at timestamp 1.0 is wrong after the drop")

    def test_no_res_dataframe_adds_no_res_column(self) -> None:
        """Without resource data no res_kib column is invented"""
        iops_df = pd.DataFrame({"timestamp_sec": [1.0, 2.0], "iops": [1000.0, 1100.0]})

        dataframes = {
            "iops": iops_df,
            "bandwidth": None,
            "mean_latency": None,
            "max_latency": None,
            "p50_latency": None,
            "p95_latency": None,
            "p99_latency": None,
            "res": None,
        }

        merged = self.formatter._merge_dataframes(dataframes)

        assert merged is not None
        self.assertNotIn("res_kib", merged.columns, "res_kib column should not exist when there is no resource data")

    def test_res_kib_gaps_stay_nan(self) -> None:
        """Timestamps with no resource sample have no res_kib value, rather than a fake 0.0"""
        iops_df = pd.DataFrame(
            {"timestamp_sec": [1.0, 2.0, 3.0, 4.0, 5.0], "iops": [1000.0, 1100.0, 1200.0, 1300.0, 1400.0]}
        )
        # A single resource sample in the middle, so gaps sit on both sides of it
        res_df = pd.DataFrame({"timestamp_sec": [3.0], "res_kib": [5000.0]})

        dataframes = {
            "iops": iops_df,
            "bandwidth": None,
            "mean_latency": None,
            "max_latency": None,
            "p50_latency": None,
            "p95_latency": None,
            "p99_latency": None,
            "res": res_df,
        }

        merged = self.formatter._merge_dataframes(dataframes)

        assert merged is not None
        self.assertEqual(
            merged["res_kib"].isna().tolist(),
            [True, True, False, True, True],
            f"res_kib gaps were filled instead of left empty: {merged['res_kib'].tolist()}",
        )

    def test_other_metrics_are_still_zero_filled(self) -> None:
        """Leaving res_kib gaps empty does not stop the other metrics being zero-filled"""
        iops_df = pd.DataFrame({"timestamp_sec": [1.0, 2.0, 3.0], "iops": [1000.0, 1100.0, 1200.0]})
        # Bandwidth has no sample at 2.0
        bandwidth_df = pd.DataFrame({"timestamp_sec": [1.0, 3.0], "bandwidth_bytes": [4096.0, 8192.0]})
        res_df = pd.DataFrame({"timestamp_sec": [1.0], "res_kib": [5000.0]})

        dataframes = {
            "iops": iops_df,
            "bandwidth": bandwidth_df,
            "mean_latency": None,
            "max_latency": None,
            "p50_latency": None,
            "p95_latency": None,
            "p99_latency": None,
            "res": res_df,
        }

        merged = self.formatter._merge_dataframes(dataframes)

        assert merged is not None
        self.assertEqual(
            merged["bandwidth_bytes"].tolist(),
            [4096.0, 0.0, 8192.0],
            "The missing bandwidth value should still be filled with 0.0",
        )
        self.assertEqual(
            merged["res_kib"].isna().tolist(),
            [False, True, True],
            "res_kib gaps should stay empty in the same frame where bandwidth is zero-filled",
        )


class TestCreateTimeseriesPointsResKib(unittest.TestCase):
    """_create_timeseries_points puts the res_kib column of a merged DataFrame into each point correctly"""

    def setUp(self) -> None:
        """Set up test fixtures"""
        self.formatter = FIOTimeSeriesParser(
            archive_directory="/tmp/test", benchmark="fio", operation="randread", blocksize="4k", numjobs="1"
        )

    def test_res_kib_value_copied_to_point(self) -> None:
        """A res_kib value in the DataFrame is copied into its point as a float"""
        merged = pd.DataFrame({"timestamp_sec": [1.0], "iops": [1000.0], "res_kib": [5000.0]})

        points = self.formatter._create_timeseries_points(merged)

        self.assertEqual(len(points), 1)
        self.assertEqual(points[0]["res_kib"], 5000.0, "res_kib was not copied into the point")
        self.assertIsInstance(points[0]["res_kib"], float)

    def test_res_kib_nan_becomes_none(self) -> None:
        """Gaps (NaN) in res_kib become None, so NaN never reaches the intermediate JSON"""
        # A value followed by a gap, a value, and a trailing gap
        merged = pd.DataFrame(
            {
                "timestamp_sec": [1.0, 2.0, 3.0, 4.0],
                "iops": [1000.0, 1100.0, 1200.0, 1300.0],
                "res_kib": [5000.0, float("nan"), 6000.0, float("nan")],
            }
        )

        points = self.formatter._create_timeseries_points(merged)

        # Comparing to None is deliberate: NaN == None is False, so an unconverted NaN fails this
        self.assertEqual(
            [point["res_kib"] for point in points],
            [5000.0, None, 6000.0, None],
            "NaN gaps in res_kib should have been converted to None",
        )

    def test_no_res_column_gives_none(self) -> None:
        """Without a res_kib column every point still has the key, set to None"""
        merged = pd.DataFrame({"timestamp_sec": [1.0, 2.0], "iops": [1000.0, 1100.0]})

        points = self.formatter._create_timeseries_points(merged)

        self.assertEqual(len(points), 2)
        for point in points:
            self.assertIn("res_kib", point, "res_kib key is missing from the point")
            self.assertIsNone(point["res_kib"], "res_kib should be None when there is no top data")


# Made with Bob
