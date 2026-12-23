"""Extraction integrity checks, with optional real SeisBench integration fixtures."""

import contextlib
import csv
import importlib.util
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock


SCRIPT = Path(__file__).resolve().parents[1] / "pnw" / "extract_pnw_subset.py"
SPEC = importlib.util.spec_from_file_location("pnw_extractor_under_test", SCRIPT)
extractor = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(extractor)


class ExtractionIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.sets = {"set_A": {"a", "b"}, "set_B": {"b"}, "set_C": set()}
        self.records = [
            {"source_trace_name": "a", "set_A": True, "set_B": False, "set_C": False},
            {"source_trace_name": "b", "set_A": True, "set_B": True, "set_C": False},
        ]

    def passes(self, records):
        return all(ok for _, ok, _ in extractor.check_output_metadata(records, ["a", "b"], self.sets))

    def test_missing_metadata_is_rejected_even_outside_smoke_prefix(self):
        with self.assertRaisesRegex(ValueError, "1 missing"):
            extractor.prepare_selection(["a"], self.sets, limit=1)

    def test_duplicate_requested_metadata_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "1 duplicated"):
            extractor.prepare_selection(["a", "b", "b"], self.sets)

    def test_candidates_outside_a_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "outside set_A"):
            extractor.prepare_selection(["a", "b", "c"], {"set_A": {"a", "b"}, "set_B": {"c"}})

    def test_empty_request_and_nonpositive_limits_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "at least one"):
            extractor.prepare_selection([], {"set_A": set()})
        for limit in (0, -1):
            with self.subTest(limit=limit), self.assertRaisesRegex(ValueError, "positive"):
                extractor.prepare_selection(["a", "b"], self.sets, limit=limit)

    def test_valid_smoke_prefix_preserves_metadata_order(self):
        self.assertEqual(extractor.prepare_selection(["unused", "b", "a"], self.sets, limit=1), ["b"])
        self.assertEqual(extractor.prepare_selection(["b", "a"], self.sets), ["b", "a"])

    def test_complete_output_passes(self):
        self.assertTrue(self.passes(self.records))

    def test_incomplete_output_fails_against_requested_count(self):
        self.assertFalse(self.passes(self.records[:1]))
        self.assertFalse(self.passes([]))

    def test_equal_count_substitution_and_duplicate_both_fail(self):
        for replacement in ("unexpected", "a"):
            records = [dict(row) for row in self.records]
            records[1]["source_trace_name"] = replacement
            with self.subTest(replacement=replacement):
                self.assertFalse(self.passes(records))

    def test_swapped_flags_fail_even_when_set_counts_match(self):
        records = [dict(row) for row in self.records]
        records[0]["set_B"], records[1]["set_B"] = True, False
        self.assertFalse(self.passes(records))

    def test_missing_flags_fail_including_an_empty_set(self):
        for key in ("set_A", "set_C"):
            records = [dict(row) for row in self.records]
            for row in records:
                del row[key]
            with self.subTest(key=key):
                self.assertFalse(self.passes(records))

    def test_boolean_strings_are_read_without_false_becoming_true(self):
        records = [{key: str(value) if isinstance(value, bool) else value for key, value in row.items()}
                   for row in self.records]
        self.assertTrue(self.passes(records))
        records[0]["set_A"] = float("nan")
        self.assertFalse(self.passes(records))

    def test_smoke_result_never_claims_full_verification(self):
        message = extractor.verification_message(True, True)
        self.assertIn("SMOKE TEST PASSED", message)
        self.assertIn("keep", message)
        self.assertNotIn("VERIFIED", message)
        self.assertNotIn("delete", message)
        self.assertIn("CHECK FAILED", extractor.verification_message(False, True))

    def test_invalid_limit_exits_before_optional_imports(self):
        result = subprocess.run([sys.executable, str(SCRIPT), "--limit", "0"], text=True,
                                capture_output=True, check=False)
        self.assertEqual(result.returncode, 2)
        self.assertIn("--limit must be a positive integer", result.stderr)


NUMERICAL_DEPS = all(importlib.util.find_spec(name) is not None for name in ("numpy", "pandas", "scipy", "h5py"))
SEISBENCH_AVAILABLE = importlib.util.find_spec("seisbench") is not None


@unittest.skipUnless(NUMERICAL_DEPS, "optional extraction dependencies are not installed")
class ExtractionPreflightTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.sets_dir = self.root / "sets"
        self.output = self.root / "output"
        self.sets_dir.mkdir()
        self.output.mkdir()
        self.metadata = self.root / "source.csv"
        self.metadata.write_text("trace_name\n\"block$0,:3,:400\"\n")
        (self.sets_dir / "candidate_A_test.csv").write_text("trace_name\n\"block$0,:3,:400\"\n")
        self.waveforms = self.root / "source.hdf5"
        self.waveforms.write_bytes(b"source-waveforms")

    def arguments(self):
        return ["--metadata", str(self.metadata), "--sets", str(self.sets_dir),
                "--waveforms", str(self.waveforms), "--out", str(self.output)]

    def test_existing_outputs_are_preserved_for_full_and_limited_runs(self):
        for filename in ("metadata.csv", "waveforms.hdf5", "extract_report.txt"):
            path = self.output / filename
            path.write_bytes(b"complete-existing-output")
            for extra in ([], ["--limit", "1"]):
                with self.subTest(filename=filename, extra=extra):
                    result = subprocess.run([sys.executable, str(SCRIPT), *self.arguments(), *extra],
                                            text=True, capture_output=True, check=False)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("Refusing to overwrite existing output files", result.stderr)
                    self.assertIn("--overwrite", result.stderr)
                    self.assertEqual(path.read_bytes(), b"complete-existing-output")
                    self.assertEqual(self.waveforms.read_bytes(), b"source-waveforms")
            path.unlink()

    def test_sources_cannot_be_replaced_even_with_overwrite(self):
        original_metadata = self.metadata
        original_waveforms = self.waveforms
        for filename in ("metadata.csv", "waveforms.hdf5"):
            source = original_metadata if filename == "metadata.csv" else original_waveforms
            destination = self.output / filename
            destination.write_bytes(source.read_bytes())
            if filename == "metadata.csv":
                self.metadata = destination
            else:
                self.waveforms = destination
            before = destination.read_bytes()
            for extra in ([], ["--overwrite"]):
                with self.subTest(filename=filename, extra=extra):
                    with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(
                            SystemExit, "Source files cannot be overwritten"):
                        extractor.main([*self.arguments(), *extra])
                    self.assertEqual(destination.read_bytes(), before)
            self.metadata, self.waveforms = original_metadata, original_waveforms
            destination.unlink()

    def test_source_aliases_cannot_be_replaced_with_overwrite(self):
        for link in (os.link, os.symlink):
            destination = self.output / "waveforms.hdf5"
            link(self.waveforms, destination)
            with self.subTest(link=link.__name__):
                with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(
                        SystemExit, "Source files cannot be overwritten"):
                    extractor.main([*self.arguments(), "--overwrite"])
                self.assertEqual(destination.read_bytes(), b"source-waveforms")
                self.assertEqual(self.waveforms.read_bytes(), b"source-waveforms")
            destination.unlink()

    def test_explicit_overwrite_passes_guard_without_early_deletion(self):
        for filename in ("metadata.csv", "waveforms.hdf5", "extract_report.txt"):
            (self.output / filename).write_bytes(b"existing-output")
        with mock.patch("h5py.File", side_effect=RuntimeError("source-opened")) as open_source:
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(RuntimeError, "source-opened"):
                extractor.main([*self.arguments(), "--overwrite"])
        open_source.assert_called_once_with(str(self.waveforms), "r")
        for filename in ("metadata.csv", "waveforms.hdf5", "extract_report.txt"):
            self.assertEqual((self.output / filename).read_bytes(), b"existing-output")

    def test_malformed_trace_locations_preserve_outputs_with_overwrite(self):
        for filename in ("metadata.csv", "waveforms.hdf5", "extract_report.txt"):
            (self.output / filename).write_bytes(b"complete-existing-output")
        for name in ("a", "block$not-a-row,:3,:400", "block$0,:3,::0", "block$0,1,:400"):
            for path in (self.metadata, self.sets_dir / "candidate_A_test.csv"):
                with path.open("w", newline="") as handle:
                    writer = csv.writer(handle)
                    writer.writerow(["trace_name"])
                    writer.writerow([name])
            with self.subTest(trace_name=name), mock.patch("h5py.File") as open_source:
                with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(
                        SystemExit, "Malformed trace location"):
                    extractor.main([*self.arguments(), "--overwrite"])
                open_source.assert_not_called()
                for filename in ("metadata.csv", "waveforms.hdf5", "extract_report.txt"):
                    self.assertEqual((self.output / filename).read_bytes(), b"complete-existing-output")

    def test_invalid_requests_preserve_existing_output(self):
        cases = {
            "missing": (["a"], {"set_A": ["a", "b"]}, "missing names"),
            "duplicate": (["a", "a", "b"], {"set_A": ["a", "b"]}, "duplicated names"),
            "outside_a": (["a", "b"], {"set_A": ["a"], "set_B": ["b"]}, "outside set_A"),
            "empty": ([], {"set_A": []}, "at least one"),
        }
        for label, (metadata_names, sets, error) in cases.items():
            with self.subTest(case=label), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                sets_dir = root / "sets"
                output = root / "output"
                sets_dir.mkdir()
                output.mkdir()
                metadata = root / "metadata.csv"
                with metadata.open("w", newline="") as handle:
                    writer = csv.writer(handle)
                    writer.writerow(["trace_name"])
                    writer.writerows([[name] for name in metadata_names])
                for key, names in sets.items():
                    with (sets_dir / f"candidate_{key[4:]}_test.csv").open("w", newline="") as handle:
                        writer = csv.writer(handle)
                        writer.writerow(["trace_name"])
                        writer.writerows([[name] for name in names])
                for filename in ("metadata.csv", "waveforms.hdf5"):
                    (output / filename).write_bytes(b"existing-output")
                result = subprocess.run(
                    [sys.executable, str(SCRIPT), "--metadata", str(metadata), "--sets", str(sets_dir),
                     "--waveforms", str(root / "not-needed.hdf5"), "--out", str(output)],
                    text=True, capture_output=True, check=False,
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(error, result.stdout + result.stderr)
                for filename in ("metadata.csv", "waveforms.hdf5"):
                    self.assertEqual((output / filename).read_bytes(), b"existing-output")


@unittest.skipUnless(NUMERICAL_DEPS and SEISBENCH_AVAILABLE, "SeisBench integration dependencies are not installed")
class ExtractionIntegrationTests(unittest.TestCase):
    def setUp(self):
        import h5py
        import numpy as np
        import pandas as pd

        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.sets_dir = self.root / "sets"
        self.sets_dir.mkdir()
        self.output = self.root / "output"
        self.names = [f"block${index},:3,:400" for index in range(2)]
        self.metadata = self.root / "metadata.csv"
        pd.DataFrame({
            "trace_name": self.names,
            "trace_sampling_rate_hz": [100, 100],
            "trace_component_order": ["ZNE", "ZNE"],
            "trace_P_arrival_sample": [100, 100],
            "trace_S_arrival_sample": [200, 200],
            "trace_start_time": ["2020-01-01T00:00:00", "2020-01-02T00:00:00"],
        }).to_csv(self.metadata, index=False)
        for key, members in {"A": self.names, "B": self.names[1:]}.items():
            pd.DataFrame({"trace_name": members}).to_csv(self.sets_dir / f"candidate_{key}_test.csv", index=False)
        self.waveforms = self.root / "source.hdf5"
        with h5py.File(self.waveforms, "w") as handle:
            fmt = handle.create_group("data_format")
            fmt.create_dataset("dimension_order", data="CW")
            fmt.create_dataset("component_order", data="ZNE")
            handle.create_group("data").create_dataset("block", data=np.sin(np.arange(2400).reshape(2, 3, 400)))
        self.arguments = ["--metadata", str(self.metadata), "--waveforms", str(self.waveforms),
                          "--sets", str(self.sets_dir), "--out", str(self.output),
                          "--before-p", "0.5", "--after-p", "1.5"]

    def run_script(self, *extra):
        result = subprocess.run([sys.executable, str(SCRIPT), *self.arguments, *extra], text=True,
                                capture_output=True, check=False)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return result

    def test_full_extraction_preserves_all_sources_and_flags(self):
        import pandas as pd
        import seisbench.data as sbd

        result = self.run_script()
        self.assertIn("VERIFIED", result.stdout)
        metadata = pd.read_csv(self.output / "metadata.csv")
        self.assertEqual(set(metadata.source_trace_name), set(self.names))
        self.assertEqual(set(metadata.loc[metadata.set_B, "source_trace_name"]), {self.names[1]})
        dataset = sbd.WaveformDataset(self.output, component_order="ZNE", dimension_order="NCW")
        self.assertEqual([dataset.get_waveforms(index).shape for index in range(len(dataset))], [(3, 100), (3, 100)])

    def test_limit_is_a_smoke_test_even_if_it_covers_all_candidates(self):
        for limit in (1, 10):
            with self.subTest(limit=limit):
                output = self.root / f"smoke-{limit}"
                result = self.run_script("--limit", str(limit), "--out", str(output))
                report = (output / "extract_report.txt").read_text()
                self.assertIn("SMOKE TEST PASSED", result.stdout)
                self.assertIn("SMOKE TEST PASSED", report)
                self.assertNotIn("VERIFIED", report)
                self.assertNotIn("delete", report)

    def test_replacing_a_complete_dataset_requires_explicit_overwrite(self):
        import pandas as pd

        self.run_script()
        before = {name: (self.output / name).read_bytes()
                  for name in ("metadata.csv", "waveforms.hdf5", "extract_report.txt")}
        result = subprocess.run([sys.executable, str(SCRIPT), *self.arguments, "--limit", "1"],
                                text=True, capture_output=True, check=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Refusing to overwrite", result.stderr)
        self.assertEqual({name: (self.output / name).read_bytes() for name in before}, before)
        result = self.run_script("--limit", "1", "--overwrite")
        self.assertIn("SMOKE TEST PASSED", result.stdout)
        self.assertEqual(len(pd.read_csv(self.output / "metadata.csv")), 1)

    def test_verification_failure_writes_report_and_exits_nonzero(self):
        import pandas as pd
        import seisbench.data as sbd

        real_dataset = sbd.WaveformDataset

        def corrupted_metadata(*args, **kwargs):
            metadata_path = Path(args[0]) / "metadata.csv"
            metadata = pd.read_csv(metadata_path)
            metadata.loc[0, "source_trace_name"] = "unexpected"
            metadata.to_csv(metadata_path, index=False)
            return real_dataset(*args, **kwargs)

        with mock.patch.object(sbd, "WaveformDataset", side_effect=corrupted_metadata):
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as raised:
                extractor.main(self.arguments)
        self.assertEqual(raised.exception.code, 1)
        report = (self.output / "extract_report.txt").read_text()
        self.assertIn("[FAIL] source trace names", report)
        self.assertIn("CHECK FAILED", report)
        self.assertNotIn("VERIFIED", report)


if __name__ == "__main__":
    unittest.main()
