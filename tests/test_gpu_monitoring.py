"""CPU-only regression tests for 16-GPU utilization reports."""

import csv
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SUMMARIZER = ROOT / "scripts/summarize_gpu_util.py"


class TestGPUMonitoring(unittest.TestCase):

    def make_samples(self, folder):
        for rank in range(16):
            path = folder / f"node{rank//4}_gpu{rank%4}_rank{rank}.csv"

            with path.open("w", newline="") as f:
                writer = csv.writer(f)

                for second in range(12):
                    writer.writerow([
                        f"2026/11/30 12:00:{second:02d}.000",
                        rank % 4,
                        f"GPU-TEST-{rank:02d}",
                        80,
                        1024,
                    ])

    def add_statuses(self, folder):
        for rank in range(16):
            (folder / f"monitor_rank{rank}.status").write_text(
                "MONITOR_COMPLETED\n"
            )

    def add_phases(self, folder):
        start = datetime(
            2026, 11, 30, 12, 0, 1,
            tzinfo=timezone.utc
        ).timestamp()

        end = datetime(
            2026, 11, 30, 12, 0, 10,
            tzinfo=timezone.utc
        ).timestamp()

        for rank in range(16):
            path = folder / f"phase_rank{rank}.csv"

            with path.open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([start, rank, 0, "start"])
                writer.writerow([end, rank, 0, "end"])

    def run_summary(self, folder):
        return subprocess.run(
            [sys.executable, str(SUMMARIZER), str(folder)],
            capture_output=True,
            text=True,
        )

    def test_missing_gpu_sample_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            self.make_samples(folder)
            self.add_phases(folder)
            self.add_statuses(folder)

            # Remove the sample at second 6 from GPU rank 0.
            monitor = folder / "node0_gpu0_rank0.csv"

            with monitor.open(newline="") as f:
                rows = list(csv.reader(f))

            rows = [
                row for row in rows
                if "12:00:06.000" not in row[0]
            ]

            with monitor.open("w", newline="") as f:
                csv.writer(f).writerows(rows)

            result = self.run_summary(folder)
            output = result.stdout + result.stderr

            self.assertNotEqual(
                result.returncode, 0,
                msg="Missing GPU sample was accepted"
            )
            self.assertIn("sampling gap", output)

    def test_failed_monitor_status_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            self.make_samples(folder)
            self.add_phases(folder)
            self.add_statuses(folder)

            (folder / "monitor_rank5.status").write_text(
                "MONITOR_FAILED_DURING_TRAINING\n"
            )

            result = self.run_summary(folder)
            output = result.stdout + result.stderr

            self.assertNotEqual(result.returncode, 0)
            self.assertIn("MONITOR STATUS VALIDATION FAILED", output)
            self.assertIn("Rank 5", output)

    def test_late_monitor_start_rejected(self):
        from datetime import datetime, timedelta

        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            self.make_samples(folder)
            self.add_phases(folder)
            self.add_statuses(folder)

            monitor = folder / "node0_gpu0_rank0.csv"

            with monitor.open(newline="") as f:
                rows = list(csv.reader(f))

            # Delay rank 0 by 3 seconds without changing
            # its total sample count or sample spacing.
            for row in rows:
                timestamp = datetime.strptime(
                    row[0], "%Y/%m/%d %H:%M:%S.%f"
                )
                row[0] = (
                    timestamp + timedelta(seconds=3)
                ).strftime("%Y/%m/%d %H:%M:%S.%f")[:-3]

            with monitor.open("w", newline="") as f:
                csv.writer(f).writerows(rows)

            result = self.run_summary(folder)
            output = result.stdout + result.stderr

            self.assertNotEqual(
                result.returncode, 0,
                msg="Late-starting GPU monitor was accepted"
            )
            self.assertIn(
                "TRAINING WINDOW COVERAGE FAILED", output
            )
            self.assertIn("GPU-TEST-00", output)

    def test_missing_phases_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            self.make_samples(folder)
            self.add_statuses(folder)

            result = self.run_summary(folder)
            output = result.stdout + result.stderr

            self.assertNotEqual(result.returncode, 0)
            self.assertIn(
                "No training-phase markers found", output
            )

    def test_complete_training_report_accepted(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            self.make_samples(folder)
            self.add_phases(folder)
            self.add_statuses(folder)

            result = self.run_summary(folder)
            output = result.stdout + result.stderr

            self.assertEqual(
                result.returncode, 0, msg=output
            )
            self.assertIn(
                "Average training GPU utilization: 80.00%",
                output
            )
            self.assertIn(
                "TRAINING-PHASE VALIDATION PASSED",
                output
            )


if __name__ == "__main__":
    unittest.main()
