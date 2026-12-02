"""Offline tests: no model load, code execution, download, or Docker required."""
import contextlib
import gzip
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import prepare
from common import (EXPECTED_IDS, read_jsonl, summarize_results, trim_completion,
                    validate_data, validate_ids, write_json)
from generate import load_completed


class ProtocolTests(unittest.TestCase):
    def test_indentation_is_preserved(self):
        self.assertEqual(trim_completion("    return 1\n\ndef next():\n    pass"),
                         ("    return 1\n", "\ndef"))

    def test_nested_definition_is_not_top_level_stop(self):
        text = "    def helper():\n        return 1\n    return helper()"
        self.assertEqual(trim_completion(text), (text, None))

    def test_earliest_stop_wins(self):
        self.assertEqual(trim_completion("    return 1\n# end\ndef other():"),
                         ("    return 1", "\n#"))

    def test_duplicate_rejected(self):
        with self.assertRaises(ValueError):
            validate_ids([{"task_id": "HumanEval/0"}] * 164)

    def test_full_task_set_accepted(self):
        validate_ids([{"task_id": task} for task in EXPECTED_IDS])

    def test_plus_requires_both_base_and_extra(self):
        data = {"eval": {"a": [{"base_status": "pass", "plus_status": "fail"}],
                         "b": [{"base_status": "fail", "plus_status": "pass"}],
                         "c": [{"base_status": "pass", "plus_status": "pass"}]}}
        summary = summarize_results(data, {"a", "b", "c"})
        self.assertEqual(summary["he_passed"], 2)
        self.assertEqual(summary["heplus_passed"], 1)

    def test_missing_plus_score_rejected(self):
        with self.assertRaises(ValueError):
            summarize_results({"eval": {"a": [{"base_status": "pass", "plus_status": None}]}}, {"a"})

    def test_multi_sample_protocol_rejected(self):
        with self.assertRaises(ValueError):
            summarize_results({"eval": {"a": [{}, {}]}}, {"a"})

    def test_data_preparation_separates_answers_and_locks_bytes(self):
        rows = [{"task_id": task, "prompt": "def f(x):\n", "entry_point": "f",
                 "canonical_solution": "    return x\n", "contract": "",
                 "base_input": [[1]], "plus_input": [[2]], "atol": 0} for task in EXPECTED_IDS]
        raw = ("\n".join(json.dumps(row) for row in rows) + "\n").encode()
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            with patch("urllib.request.urlopen", return_value=io.BytesIO(gzip.compress(raw))):
                with contextlib.redirect_stdout(io.StringIO()):
                    prepare.prepare(directory)
            prompts, _ = validate_data(directory)
            self.assertTrue(all(set(row) == {"task_id", "prompt", "entry_point"} for row in prompts))
            self.assertEqual(len(read_jsonl(directory / "canonical.jsonl")), 164)
            with patch("urllib.request.urlopen", side_effect=AssertionError("Unexpected re-download")):
                with contextlib.redirect_stdout(io.StringIO()):
                    prepare.prepare(directory)
            with (directory / "prompts.jsonl").open("a") as stream:
                stream.write("\n")
            with self.assertRaises(ValueError):
                validate_data(directory)

    def test_resume_rejects_changed_identity(self):
        with tempfile.TemporaryDirectory() as temporary:
            case = Path(temporary)
            write_json(case / "items/HumanEval_0.json", {"task_id": "HumanEval/0",
                       "identity": "old", "completion": "    return 1"})
            with self.assertRaises(ValueError):
                load_completed(case, [{"task_id": "HumanEval/0"}], "new")

    def test_resume_accepts_complete_atomic_item(self):
        with tempfile.TemporaryDirectory() as temporary:
            case = Path(temporary)
            row = {"task_id": "HumanEval/0", "identity": "same", "completion": "    return 1"}
            write_json(case / "items/HumanEval_0.json", row)
            (case / "items/incomplete.tmp").write_text("broken")
            self.assertEqual(load_completed(case, [{"task_id": "HumanEval/0"}], "same"), {"HumanEval/0": row})


if __name__ == "__main__":
    unittest.main()
