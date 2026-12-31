"""CPU regression checks for the W8 family checkpoints and converter boundary."""

from pathlib import Path
import tempfile
import unittest

import onnx
import torch
from safetensors.torch import save_file

from converter.flashrelay_convert import UserError
from converter.flashrelay_convert.checkpoint import detect_family
from converter.flashrelay_convert.onnx_export import export_onnx, read_manifest
from converter.flashrelay_convert.init_denoise import initialize
from flashrelay_arch import FlashRelayDenoise, LumaGuard, flashrelay_details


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


class DenoiseTests(unittest.TestCase):
    def test_transfer_keeps_details_weights_without_accepting_mixed_checkpoints(self):
        details = flashrelay_details()
        source = details.state_dict()
        denoise = FlashRelayDenoise.from_details(source)
        converted = denoise.state_dict()
        self.assertEqual(detect_family(source), ("flashrelay_details", 2))
        self.assertEqual(detect_family(converted), ("flashrelay_denoise", 2))
        self.assertEqual(converted.keys() - source.keys(), {"luma_guard.strength"})
        for name in source.keys() - {"_flashrelay_schema"}:
            self.assertTrue(torch.equal(source[name], converted[name]), name)
        with self.assertRaises(ValueError):
            details.load_state_dict(converted, strict=False)
        with self.assertRaises(ValueError):
            denoise.load_state_dict(source, strict=False)
        del converted["luma_guard.strength"]
        with self.assertRaises(UserError):
            detect_family(converted)
        legacy = dict(source, _flashrelay_schema=torch.tensor([12, 0, 0], dtype=torch.int32))
        with self.assertRaises(ValueError):
            denoise.load_state_dict(legacy, strict=False)

    def test_guard_reduces_four_pixel_grid_and_preserves_display_chroma(self):
        guard = LumaGuard()
        lr = torch.tensor([0.67, 0.55, 0.42]).view(1, 3, 1, 1).expand(1, 3, 32, 32)
        base = torch.nn.functional.interpolate(lr, scale_factor=2, mode="bicubic", align_corners=False)
        phase = torch.tensor([1., 0., -1., 0.]).repeat(16)
        raw = base + (phase.view(64, 1) + phase) * (2. / 255)
        raw[..., :2, :2] = torch.tensor([-0.01, 0.2, 1.03]).view(1, 3, 1, 1)
        clean = guard(lr, raw, base)
        interior = (..., slice(24, 40), slice(24, 40))
        self.assertLess((clean - base)[interior].abs().mean(), (raw - base)[interior].abs().mean() / 2)
        self.assertTrue(torch.equal(clean[..., :2, :2], raw[..., :2, :2]))
        torch.testing.assert_close(clean.clamp(0, 1).diff(dim=1), raw.clamp(0, 1).diff(dim=1),
                                   rtol=0, atol=2e-7)

    def test_grid_near_clipping_can_return_to_original_brightness(self):
        guard = LumaGuard()
        lr = torch.tensor([5., 250.]).view(2, 1, 1, 1).expand(2, 3, 32, 32) / 255
        base = lr.repeat_interleave(2, 2).repeat_interleave(2, 3)
        wave = torch.tensor([1., 1., -1., -1.]).repeat(16)
        raw = base + wave[:, None] * wave[None, :] * (4 / 255)
        corrected = guard(lr, raw, base)
        torch.testing.assert_close(corrected, base, atol=2e-6, rtol=0.)

    def test_converter_keeps_guard_and_does_not_overwrite_existing_weights(self):
        with tempfile.TemporaryDirectory() as folder:
            donor = Path(folder, "details.safetensors")
            target = Path(folder, "denoise.safetensors")
            save_file(flashrelay_details().state_dict(), str(donor))
            initialize(donor, target)
            with self.assertRaises(FileExistsError):
                initialize(donor, target)
            data, _ = export_onnx(target)
        manifest = read_manifest(data)
        self.assertEqual(manifest["family"], "flashrelay_denoise")
        self.assertEqual(manifest["schema"], [-6, 5, 8, 0, 0, 128, 12])
        ops = [node.op_type for node in onnx.load_from_string(data).graph.node]
        self.assertEqual(ops[-2:], ["Six_PlusFuse59", "Six_LumaGuard"])
