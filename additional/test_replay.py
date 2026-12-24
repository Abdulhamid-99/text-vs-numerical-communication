"""Failure cases for the public replay, using disposable copies only."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import compare_run
import packages
import public_inputs
import verify
from s4.calibration_json_measurements.methods.grid_grammar import GridGrammar, TokenGrammar


class ReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory(prefix="check-study-")
        cls.addClassCleanup(temporary.cleanup)
        cls.work = Path(temporary.name)
        packages.unpack(cls.work)
        cls.s4 = cls.work / "s4"

    def replace_bytes(self, relative, data):
        path = self.s4 / relative
        self.addCleanup(path.write_bytes, path.read_bytes())
        path.write_bytes(data)

    def test_historical_cross_checks(self):
        verify.check_state_links(self.s4)

    def test_corrupt_archive_stops_before_unpacking(self):
        with tempfile.TemporaryDirectory() as d:
            fake = Path(d)
            (fake / "evidence").mkdir()
            (fake / "evidence/Supplement_S4.zip").write_bytes(b"truncated")
            with patch.object(packages, "ROOT", fake), self.assertRaisesRegex(ValueError, "SHA-256"):
                packages.unpack(fake)
            self.assertFalse((fake / "s4").exists())

    def test_incomplete_execution_is_not_a_scored_zero(self):
        name = "calibration_json_measurements/provenance.json"
        payload = packages.read(self.s4 / name)
        payload["stages"]["qwen_json_text"].update(status="failed", completed_inputs=63)
        self.replace_bytes(name, json.dumps(payload).encode())
        with self.assertRaisesRegex(ValueError, "Incomplete calibration"):
            verify.check_state_links(self.s4)

    def test_repeated_observation_cannot_replace_a_missing_one(self):
        name = "calibration_json_measurements/tables/json/observations.csv"
        lines = (self.s4 / name).read_bytes().splitlines(keepends=True)
        lines[-1] = lines[-2]
        self.replace_bytes(name, b"".join(lines))
        with self.assertRaisesRegex(ValueError, "duplicate navigation"):
            verify.check_state_links(self.s4)

    def test_changed_packet_does_not_match_the_family(self):
        name = "state_gpu_methods/experiments/state/inputs_v1/qwen/input.json"
        payload = packages.read(self.s4 / name)
        payload["items"][0]["packet_sha256"] = "0" * 64
        self.replace_bytes(name, json.dumps(payload).encode())
        with self.assertRaisesRegex(ValueError, "Packet/result mismatch"):
            verify.check_state_links(self.s4)

    def test_changed_analysis_copy_is_reported(self):
        name = "offline_measurements/pca_summary.csv"
        self.replace_bytes(name, (self.s4 / name).read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "changed source or table"):
            packages.check_copies(self.work)

    def test_retained_run_cannot_overwrite_existing_files(self):
        with patch.object(verify.sys, "argv", ["verify.py", "--keep", str(self.work)]):
            with self.assertRaises(FileExistsError):
                verify.main()

    def test_incorrect_record_archive_is_rejected_before_writing(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            target = folder / "experiments/calibration_json"
            target.mkdir(parents=True)
            (target / "gpu_stage.py").touch()
            archive = folder / "wrong.zip"
            archive.write_bytes(b"wrong release")
            with self.assertRaisesRegex(ValueError, "experiment-records"):
                public_inputs.prepare(folder, archive)
            self.assertFalse((target / "inputs").exists())

    def test_incomplete_navigation_job_cannot_be_scored(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            worker = folder / "outputs/qwen_json_text"
            worker.mkdir(parents=True)
            lock = public_inputs.stage_locks()["qwen_json_text"]
            (worker / "lock.json").write_text(json.dumps(lock), encoding="utf8")
            (worker / "status.json").write_text(json.dumps(
                {"state": "failed", "planned": 64, "completed": 63}), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "Incomplete run"):
                public_inputs.load_outputs(folder, "text")

    def test_duplicate_response_keys_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "repeated"):
            public_inputs.indexed([{"id": "same"}, {"id": "same"}], "id", 2)

    def test_short_xkv_run_cannot_match_the_full_panel(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            results = folder / "experiments/baseline_coverage/results"
            results.mkdir(parents=True)
            (results / "status.json").write_text(json.dumps(
                {"status": "completed", "complete": 62, "expected": 64}), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "Incomplete XKV"):
                compare_run.compare_xkv(folder, self.s4)

    def test_grammar_allows_either_value_at_every_cell_and_abstention(self):
        for size in (5, 6):
            grammar = GridGrammar(size, size)
            self.assertTrue(grammar.complete(grammar.step(grammar.initial, "UNKNOWN")))
            for position in range(size * size):
                for background, marker in ((".", "#"), ("#", ".")):
                    grid = [background * size for _ in range(size)]
                    r, c = divmod(position, size)
                    grid[r] = grid[r][:c] + marker + grid[r][c + 1:]
                    for indent in (None, 2):
                        output = json.dumps({"grid": grid}, indent=indent)
                        state = grammar.step(grammar.initial, output)
                        self.assertIsNotNone(state)
                        self.assertTrue(grammar.complete(state))
            for invalid in ("{}", "UNKNOWNx", '{"grid":["...."]}', '{"grid":[0]}', "null"):
                state = grammar.step(grammar.initial, invalid)
                self.assertTrue(state is None or not grammar.complete(state))

    def test_token_mask_stops_at_the_end_of_a_complete_answer(self):
        grammar = TokenGrammar(None, 5, 5, [0], pieces={1: "UNKNOWN", 2: "{", 3: "UNKNOWNx"})
        mask = grammar.callback(2)
        self.assertEqual(set(mask(0, [8, 8])), {1, 2})
        self.assertEqual(mask(0, [8, 8, 1]), [0])
        with self.assertRaisesRegex(RuntimeError, "token order"):
            mask(0, [8, 8, 1])


if __name__ == "__main__":
    unittest.main(verbosity=2)
