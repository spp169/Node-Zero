"""CPU-only regression checks for NCCL result summarization.

Run from repo root:
    python -m unittest discover -s tests -p 'test_nccl_summary.py' -v
"""
import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "summarize_nccl_collectives.py"
FOUR_GPU = ROOT / "results" / "tirth_nccl" / "nccl_4gpu_62382779.json"


class NCLSummaryTests(unittest.TestCase):
    def invoke(self, *files, output):
        return subprocess.run(
            [sys.executable, str(SCRIPT), "--inputs", *(str(p) for p in files),
             "--out", str(output)],
            cwd=ROOT, text=True, capture_output=True,
            check=False,
        )

    def test_real_four_gpu_artifact(self):
        self.assertTrue(FOUR_GPU.is_file(), "Tracked four-GPU evidence is missing")
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "summary.csv"
            run = self.invoke(FOUR_GPU, output=out)
            self.assertEqual(run.returncode, 0, run.stderr)
            with out.open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 3)
            self.assertEqual([int(r["message_mib"]) for r in rows], [1, 16, 64])
            self.assertEqual({r["slurm_job_id"] for r in rows}, {"62382779"})
            self.assertEqual({r["gpus"] for r in rows}, {"4"})
            for row in rows:
                self.assertGreater(float(row["mean_ms_per_collective"]), 0)
                self.assertGreater(float(row["payload_gib_per_s"]), 0)
                self.assertEqual(row["trials"], "3")

    def test_duplicate_input_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "duplicate.csv"
            run = self.invoke(FOUR_GPU, FOUR_GPU, output=out)
            self.assertNotEqual(run.returncode, 0)
            self.assertIn("Repeated job/size", run.stderr)
            self.assertFalse(out.exists())

    def test_missing_trials_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            malformed = json.loads(FOUR_GPU.read_text())
            malformed["results"][0]["per_trial_ms_per_collective"].pop()
            path = folder / "invalid.json"
            path.write_text(json.dumps(malformed))
            out = folder / "invalid.csv"
            run = self.invoke(path, output=out)
            self.assertNotEqual(run.returncode, 0)
            self.assertIn("Trial count mismatch", run.stderr)
            self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
