import contextlib
import math
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from mixed_objective import DOMAINS, candidates, WEIGHTS
from mixed_support import HERE, identity, load, output_path, sha, verify_stage, write
from test_cli import parse_arguments, runner
from weighted_objective import NORMALIZED, aggregate, objective_spec, select_normalized


def trials(values, coefficient=.5):
    return [dict(projection=p, **aggregate(row, DOMAINS, objective_spec(NORMALIZED, coefficient)))
            for p, row in zip(WEIGHTS, values)]


class NormalizedTests(unittest.TestCase):
    def test_formula_actual_choice_and_scale(self):
        rows = trials([(1,6,5),(3,6,3)])  # Both have raw mean 4.
        winner, scales, scale_mean = select_normalized(rows, .5)
        self.assertEqual(tuple(scales.values()), (2,6,4))
        self.assertEqual(scale_mean, 4)
        self.assertEqual([r["objective"] for r in rows], [6.5,7])
        self.assertEqual(winner["projection"], "q")
        larger = trials([(10,60,50),(30,60,30)])
        winner2, _, _ = select_normalized(larger,.5)
        self.assertEqual(winner2["projection"], "q")
        self.assertEqual(larger[0]["objective"], 65)

    def test_raw_winner_can_reverse_and_zero_matches_mean(self):
        values = [(5,1,1),(4,2,2)]
        rows = trials(values)
        raw = min(rows, key=lambda r:r["mean"]+.5*max(r["domain_means"].values()))
        chosen, _, _ = select_normalized(rows,.5)
        self.assertEqual(raw["projection"], "k")
        self.assertEqual(chosen["projection"], "q")
        rows = trials([(0,0,0),(0,0,0)])
        winner, _, _ = select_normalized(rows,.5)
        self.assertEqual((winner["projection"],winner["objective"]),("q",0))
        rows = trials([(0,1,5),(0,2,3)])
        winner, _, _ = select_normalized(rows,0)
        self.assertEqual(winner["objective"],min(r["mean"] for r in rows))
        self.assertNotIn("general", winner["relative_errors"])
        self.assertTrue(all(math.isfinite(r["objective"]) for r in rows))

    def test_feasible_pool_changes_next_step(self):
        start = dict.fromkeys(WEIGHTS,0.0)
        start["k"] = .875
        rows = [dict(projection=p, **aggregate([1,2,3],DOMAINS,objective_spec(NORMALIZED,.5)))
                for p,_ in candidates(start)]
        self.assertEqual(len(rows),6)
        self.assertNotIn("k", [r["projection"] for r in rows])
        winner, scales, _ = select_normalized(rows,.5)
        self.assertEqual((winner["projection"],scales["code"]),("q",3))

    def test_verified_grab_import_isolated_from_donor(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            model = base/"model"
            config = {"num_hidden_layers":28, "hidden_size":3584}
            write(model/"config.json",config)
            rows = [{"sample_id":"a","domain":"code","n_tokens":2}]
            def cal(mode):
                return identity(parse_arguments(["grab","--objective",mode,"--coefficient",".5"]),rows,model,config)
            src, dst = base/"old",base/"new"
            old, new = cal("mean_max"),cal(NORMALIZED)
            old["mixed_lock_sha256"] = sha(HERE/"reference/legacy-coeff-lock.json")
            runner.save_identity(src,old)
            records = src/"records"
            shutil.copyfile(HERE/"reference/legacy-coeff-lock.json",records/"mixed-lock.json")
            layers = {}
            for i in range(28):
                def entry(rel):
                    path=output_path(src)/rel
                    path.parent.mkdir(parents=True,exist_ok=True)
                    path.write_bytes(rel.encode())
                    return {"path":rel,"sha256":sha(path)}
                layers[str(i)]=dict(**entry(f"activations/act_{i}.pt"),histograms={"q":entry(f"histograms/{i}/q.pt")})
            write(records/"grab-audit.json",{"status":"passed","layers":layers})
            write(records/"grab.json",{"status":"passed","audit_sha256":sha(records/"grab-audit.json"),
                  "calibration_identity_sha256":sha(records/"calibration.json")})
            with patch.object(runner,"RUNS",base), patch.object(runner,"experiment_lock",return_value=contextlib.nullcontext()):
                runner.reuse_grab(src,dst,new)
                verify_stage(dst,"grab",new)
                self.assertEqual(load(records/"calibration.json"),old)
                self.assertFalse((output_path(dst)/"lookup").exists())
                with self.assertRaises(ValueError):
                    runner.reuse_grab(src,base/"invalid",{**new,"tokens":18001})


if __name__ == "__main__":
    unittest.main(verbosity=2)
