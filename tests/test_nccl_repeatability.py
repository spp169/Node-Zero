"""CPU-only checks for across-job NCCL variability, using synthetic fixture copies."""
import json
import tempfile
import unittest
from pathlib import Path

from scripts.summarize_nccl_repeatability import summarize


ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = ROOT / "results" / "tirth_nccl" / "nccl_4gpu_62382779.json"


class NCCLRepeatabilityTests(unittest.TestCase):
    def fixture(self, folder, job_id, multiplier=1.0, short=False):
        data = json.loads(ORIGINAL.read_text())
        data["slurm_job_id"] = str(job_id)
        for item in data["results"]:
            item["per_trial_ms_per_collective"] = [
                v * multiplier for v in item["per_trial_ms_per_collective"]
            ]
            item["mean_ms_per_collective"] *= multiplier
        if short:
            data["results"].pop()
        out = folder / f"{job_id}.json"
        out.write_text(json.dumps(data))
        return out

    def test_two_independent_jobs_have_between_job_sd(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            paths = [self.fixture(folder, "a"), self.fixture(folder, "b", 1.1)]
            rows = summarize(paths)
            self.assertEqual(len(rows), 3)
            self.assertEqual([r["message_mib"] for r in rows], [1, 16, 64])
            self.assertTrue(all(r["independent_jobs"] == 2 for r in rows))
            self.assertTrue(all(float(r["between_job_sample_sd_ms"]) > 0 for r in rows))

    def test_repeated_job_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            path = self.fixture(folder, "a")
            with self.assertRaisesRegex(ValueError, "Repeated Slurm job"):
                summarize([path, path])

    def test_missing_message_size_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            paths = [self.fixture(folder, "a"), self.fixture(folder, "b", short=True)]
            with self.assertRaisesRegex(ValueError, "Message sizes do not match"):
                summarize(paths)

    def test_mismatched_trial_settings_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            a = self.fixture(folder, "a")
            b = self.fixture(folder, "b")
            data = json.loads(b.read_text())
            data["iterations_per_trial"] += 1
            b.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "Different GPU counts"):
                summarize([a, b])


if __name__ == "__main__":
    unittest.main()
