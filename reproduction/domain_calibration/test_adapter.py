"""Tiny CUDA integration against the actual upstream collection/greedy functions."""
from __future__ import annotations

import contextlib
import copy
import io
import json
import os
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest.mock import patch

os.environ["USE_TF"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from support import CORPUS, HERE, ROOT, RUNTIME, base_identity, experiment_lock, load, load_inputs, sha, verify_hf_tokenization, write
from collect import collect_layers, inspect_activations
from allocate import allocate_layers, validate_lookup

sys.path.insert(0, str(RUNTIME))


class InputAndLifecycleTests(unittest.TestCase):
    def test_real_frozen_40_examples_and_hf_tokenizer(self):
        revision = load(CORPUS / "manifest.json")["tokenizer_revision"]
        tokenizer = ROOT / "cache/huggingface/hub/models--Qwen--Qwen2.5-7B/snapshots" / revision
        rows, spec, verification = load_inputs("general", 42, 18000, tokenizer / "tokenizer.json")
        self.assertEqual((len(rows), sum(x["n_tokens"] for x in rows)), (40, 18000))
        self.assertEqual(spec["examples"], 40)
        self.assertEqual(verification["files"], 30)
        verify_hf_tokenization(rows, tokenizer)

    def test_first_20_truncation_shape_and_nan_rejected(self):
        import torch
        tensors = [torch.zeros(1, 8, 64) for _ in range(40)]
        with self.assertRaisesRegex(ValueError, "count mismatch"):
            inspect_activations(tensors[:20], [8]*40, 64)
        with self.assertRaisesRegex(ValueError, "shape mismatch"):
            inspect_activations(tensors, [9]*40, 64)
        tensors[39][0, 0, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            inspect_activations(tensors, [8]*40, 64)

    def test_lock_exclusion_and_exception_cleanup(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "reproduction/checks", prefix="domain-lock-test-") as folder:
            with patch("support.RUNTIME", Path(folder)):
                with self.assertRaisesRegex(RuntimeError, "simulated"):
                    with experiment_lock("grab", Path(folder)):
                        with self.assertRaisesRegex(RuntimeError, "Active or stale lock"):
                            with experiment_lock("allocate", Path(folder)):
                                self.fail("Concurrent operation was allowed")
                        raise RuntimeError("simulated")
                self.assertFalse((Path(folder) / ".reproduction-active.lock").exists())

    def test_result_overwrite_and_condition_mix_are_rejected(self):
        # Import by path because the legacy runner has the same basename.
        import importlib.util
        spec = importlib.util.spec_from_file_location("domain_runner_under_test", HERE / "run.py")
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        with tempfile.TemporaryDirectory(dir=ROOT / "reproduction/checks", prefix="domain-state-test-") as folder:
            run = Path(folder)
            runner.verify_run(run, {"domain":"general"}, "grab")
            write(run / "records/identity.json", base_identity())
            write(run / "records/calibration.json", {"domain":"general"})
            with self.assertRaisesRegex(ValueError, "empty run directory"):
                runner.verify_run(run, {"domain":"general"}, "grab")
            with self.assertRaisesRegex(ValueError, "condition or implementation changed"):
                runner.verify_run(run, {"domain":"math"}, "allocate")


class TinyCudaIntegration(unittest.TestCase):
    def test_upstream_equivalence_full_count_and_real_greedy(self):
        import torch
        from datasets import Dataset
        from transformers import Qwen2Config
        from wina.model import Qwen2SparseForCausalLM
        from utils.tensor_transform import tensor_transform
        from wina import greedyopt
        if not torch.cuda.is_available():
            self.skipTest("CUDA is needed by the unmodified upstream histogram code")
        torch.set_num_threads(1)
        config = Qwen2Config(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                            num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128,
                            attention_dropout=0, pad_token_id=0)
        config._attn_implementation = "sdpa"
        tokens = [[1+(i*11+j)%126 for j in range(8+i%5)] for i in range(40)]
        lengths = list(map(len, tokens))

        def make_model(output, grabbing):
            torch.manual_seed(1234)
            model = Qwen2SparseForCausalLM(copy.deepcopy(config)).half().eval()
            model.build_sparse_layers(str(output / "histograms"), grabbing, "wina", "threshold", None)
            if not grabbing:
                model.reset_sparsities()
            tensor_transform(model)
            return model

        class FixedTokenizer:
            def __call__(self, text, **kwargs):
                return {"input_ids":tokens[int(text)]}

        with tempfile.TemporaryDirectory(dir=ROOT / "reproduction/checks", prefix="domain-cuda-test-") as folder:
            base = Path(folder)
            output, reference = base / "adapter", base / "original"
            log = io.StringIO()
            with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                adapted_model = make_model(output, True)
                original_model = make_model(reference, True)
                audit = collect_layers(adapted_model, tokens, output, base / "grab-audit.json")
                dataset = Dataset.from_list([{"instruction":"", "input":"", "output":"", "text":str(i)} for i in range(40)])
                arguments = ["grab_acts.py", "--model_name", "tiny", "--output_path", str(reference),
                             "--sparse_mode", "wina", "--transform", "--sample_size", "40"]
                with patch("utils.utils.get_sparse_model", return_value=original_model), \
                     patch("utils.utils.get_tokenizer", return_value=FixedTokenizer()), \
                     patch("utils.data.get_dataset", return_value=dataset), patch.object(sys, "argv", arguments):
                    runpy.run_path(str(RUNTIME / "wina/grab_acts.py"), run_name="__main__")
                for index in range(2):
                    actual = torch.load(output / f"activations/act_{index}.pt", weights_only=True)
                    old = torch.load(reference / f"activations/act_{index}.pt", weights_only=True)
                    self.assertEqual((len(actual), len(old)), (40, 20))
                    for left, right in zip(actual[:20], old):
                        self.assertTrue(torch.equal(left, right), "Original and new activations differ")
                    for module in ("self_attn", "mlp"):
                        name = f"histograms/layer-{index}/{module}/histograms.pt"
                        actual_hist = torch.load(output / name, weights_only=True)
                        original_hist = torch.load(reference / name, weights_only=True)
                        self.assertEqual(set(actual_hist), set(original_hist))
                        for key in actual_hist:
                            self.assertTrue(torch.equal(actual_hist[key], original_hist[key]), f"Histogram differs: {index}/{module}/{key}")
                del adapted_model, original_model
                model = make_model(output, False)
                # One greedy step is enough to exercise every projection and every sample.
                with patch.object(greedyopt, "layer_forward", wraps=greedyopt.layer_forward) as forwards:
                    allocation = allocate_layers(model, output, audit, base / "allocate-audit.json", 40, lengths, target=0.001)
                    self.assertEqual(forwards.call_count, 2*40*(1+7+1))
                self.assertEqual(allocation["sample_size_argument"], 40)
                self.assertEqual(allocation["status"], "passed")
                with self.assertRaisesRegex(ValueError, "Lookup output already exists"):
                    allocate_layers(model, output, audit, base / "allocate-again.json", 40, lengths, target=0.001)
                for index in range(2):
                    path = output / f"lookup/layer-{index}/results.csv"
                    self.assertEqual(validate_lookup(path, target=0.001)["rows"], 1)
                    with self.assertRaisesRegex(ValueError, "Incomplete"):
                        validate_lookup(path, target=0.66)
                del model
                torch.cuda.empty_cache()
            (ROOT / "reproduction/checks/domain-adapter-tiny-test.log").write_text(log.getvalue(), encoding="utf-8")


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    from support import write
    import torch
    import transformers
    write(ROOT / "reproduction/checks/domain-adapter-local-test.json",
          {"status":"passed" if result.wasSuccessful() and not result.skipped else "failed_or_incomplete",
           "tests_run":result.testsRun, "failures":len(result.failures), "errors":len(result.errors),
           "skipped":len(result.skipped), "torch":torch.__version__, "transformers":transformers.__version__,
           "gpu":torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
           "tested_sources":{p.name:sha(p, normalized=True) for p in HERE.glob("*.py") if p.name != "build_bundle.py"},
           "scope":"Frozen inputs plus random tiny two-layer FP16 Qwen CUDA; 40 inputs; original script histograms/first 20 activations exact match; original greedy called for all 40",
           "full_7b_execution_validated":False})
    raise SystemExit(0 if result.wasSuccessful() and not result.skipped else 1)
