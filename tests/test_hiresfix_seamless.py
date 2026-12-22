"""Periodic image edges, with real USDU crops and Core wavelet filters."""

import pytest
import torch

from Oneko_ComfyUI_Nodes.nodes import hiresfix_tiled as hires
from tests.test_moss_hiresfix_integration import (
    SmallVAE, install_native_pipeline, make_model, native_usdu, settings,
)


def test_off_preserves_existing_workflow(monkeypatch, native_usdu):
    install_native_pipeline(monkeypatch, native_usdu)
    values = settings(torch.rand(1, 48, 56, 3), make_model(8), SmallVAE(8))
    values.update(use_reference_latent=False, use_differential_diffusion=False)
    node = hires.OnekoHiResFixTiled()
    before = node.hiresfix(**values)
    after = node.hiresfix(**values, seamless_mode="off", seamless_padding=32, seamless_blend=1)
    for actual, expected in zip(after, before):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("mode,axes", [("x", (0, 16)), ("y", (16, 0)), ("xy", (16, 16))])
@pytest.mark.parametrize("compression", [8, 16])
def test_native_periodic_canvas_and_reference(monkeypatch, native_usdu, mode, axes, compression):
    calls, _ = install_native_pipeline(monkeypatch, native_usdu)
    image = torch.linspace(.1, .8, 2 * 48 * 56 * 3).reshape(2, 48, 56, 3)
    vae = SmallVAE(compression)
    values = settings(image, make_model(compression), vae)
    values.update(seamless_mode=mode, seamless_padding=16, seamless_blend=8, batch_size=2,
                  use_differential_diffusion=False)
    result, raw, seed = hires.OnekoHiResFixTiled().hiresfix(**values)
    assert result.shape == raw.shape == (2, 96, 112, 3)
    assert seed == 17 and calls and torch.isfinite(result).all()
    torch.testing.assert_close(raw, image.repeat_interleave(2, 1).repeat_interleave(2, 2))
    py, px = axes
    assert vae.encodes[0][0] == (2, 96 + 2 * py, 112 + 2 * px, 3)
    for call in calls:
        ref, = call["positive"][0][1]["reference_latents"]
        assert ref.shape[0] == call["latent"].shape[0]
        if compression == 8:
            assert ref.shape == call["latent"].shape
        else:
            torch.testing.assert_close(ref, vae.encodes[0][2].repeat_interleave(ref.size(0) // 2, 0))


@pytest.mark.parametrize("pads", [(0, 8), (8, 0), (8, 8)])
def test_fold_is_periodic_only_along_selected_axes(pads):
    pixels = torch.rand(2, 33, 47, 3)
    canvas = hires._wrap_image(pixels, pads, alignment=16)
    assert canvas.size(1) % 16 == canvas.size(2) % 16 == 0
    restored = hires._fold_texture(canvas, (33, 47), pads, 100)
    torch.testing.assert_close(restored, pixels, rtol=0, atol=0)
    # Simulate different color drift in opposite tile copies.
    y = torch.arange(canvas.size(1))[:, None]
    x = torch.arange(canvas.size(2))[None, :]
    gradient = (x + y).float()[None, ..., None]
    result = hires._fold_texture(gradient, (33, 47), pads, 8)
    for axis, pad in enumerate(pads, 1):
        gap = (result.select(axis, 0) - result.select(axis, -1)).abs().mean()
        if pad:
            assert gap < 5
        else:
            assert gap == result.size(axis) - 1
    py, px = pads
    torch.testing.assert_close(result[:, 8:-8, 8:-8], gradient[:, py+8:py+25, px+8:px+39])


def test_periodic_wavelet_matches_repeated_reference(monkeypatch):
    monkeypatch.setattr(hires.comfy.utils, "PROGRESS_BAR_ENABLED", False)
    image = torch.rand(2, 80, 96, 3)
    values = settings(image, make_model(8), SmallVAE(8))
    values.update(use_reference_latent=False, use_differential_diffusion=False,
                  color_correction="wavelet", color_strength=.75, seamless_mode="xy")
    monkeypatch.setattr(hires.ImageUpscaleWithModel, "execute",
                        lambda model, x: (x.repeat_interleave(2, 1).repeat_interleave(2, 2),))

    class Refine:
        def upscale(self, x, *args):
            return (x * .5 + .18,)

    monkeypatch.setitem(hires.nodes.NODE_CLASS_MAPPINGS, "UltimateSDUpscaleNoUpscale", Refine)
    result, raw, _ = hires.OnekoHiResFixTiled().hiresfix(**values)
    expected = hires._first_output(hires.ColorTransfer.execute(
        (raw * .5 + .18).repeat(1, 3, 3, 1), image.repeat(1, 3, 3, 1),
        "wavelet", {"source_stats": "per_frame"}, .75,
    ))
    torch.testing.assert_close(result, expected[:, 160:320, 192:384], atol=1e-6, rtol=0)


def test_masks_and_external_reference_follow_same_edges():
    mask = torch.arange(64 * 80).view(1, 64, 80).float()
    ref = torch.arange(8 * 10).view(1, 1, 1, 8, 10).float()
    before = [[None, {"mask": mask, "reference_latents": [ref]}]]
    _, meta = hires._texture_conditioning(before, (8, 16), (64, 80), 8)[0]
    assert before[0][1]["mask"] is mask and before[0][1]["reference_latents"][0] is ref
    torch.testing.assert_close(meta["mask"][:, :8, :16], mask[:, -8:, -16:])
    torch.testing.assert_close(meta["reference_latents"][0][..., :1, :2], ref[..., -1:, -2:])
