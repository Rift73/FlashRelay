"""CPU regression checks for the W8 Details checkpoint and converter boundary."""

from pathlib import Path
import tempfile
import unittest

import onnx
import torch
from safetensors.torch import save_file

from converter.flashrelay_convert import UserError
from converter.flashrelay_convert.checkpoint import detect_family
from converter.flashrelay_convert.onnx_export import export_onnx, read_manifest
from flashrelay_arch import flashrelay_details


class DetailsTests(unittest.TestCase):
    def test_incompatible_six_weights_are_not_partial_loads(self):
        model = flashrelay_details()
        state = model.state_dict()
        # W16 has matching parameter shapes but different attention windows.
        for marker in ([-6, 4, 16, 0, 0, 128, 12], [-6, 3, 32, 48, 5, 128, 12]):
            bad = dict(state, _flashrelay_schema=torch.tensor(marker, dtype=torch.int32))
            with self.assertRaises(ValueError):
                model.load_state_dict(bad, strict=False)
            with self.assertRaises(UserError):
                detect_family(bad)

        state["groups.0.six.ocab.table"] = torch.zeros(6241, 4)
        with self.assertRaises(ValueError):
            model.load_state_dict(state, strict=False)
        with self.assertRaises(UserError):
            detect_family(state)

    def test_incomplete_reconstruction_is_rejected_before_export(self):
        model = flashrelay_details()
        for key in ("hr_refine.weight", "plus.group_gain", "plus.project.weight", "plus.hr.weight"):
            with self.subTest(key=key):
                state = model.state_dict()
                del state[key]
                with self.assertRaises(UserError):
                    detect_family(state)
                with self.assertRaises(ValueError):
                    model.load_state_dict(state, strict=False)

    def test_public_checkpoint_exports_without_overlap_plugins(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "details.safetensors")
            save_file(flashrelay_details().state_dict(), str(path))
            data, _ = export_onnx(path)
        manifest = read_manifest(data)
        self.assertEqual(manifest["schema"], [-6, 4, 8, 0, 0, 128, 12])
        ops = [node.op_type for node in onnx.load_from_string(data).graph.node]
        self.assertNotIn("Six_Overlap32Pair", ops)
        self.assertEqual(ops.count("Six_ConvGate"), 5)
        self.assertEqual(ops.count("Six_ECA"), 6)
        self.assertIn("Six_PlusFuse59", ops)
