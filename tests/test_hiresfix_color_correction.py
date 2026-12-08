"""HiResFix color correction with real Core wavelets and no model weights."""

from types import SimpleNamespace

import pytest
import torch

from comfy_extras.nodes_post_processing import ColorTransfer
from Oneko_ComfyUI_Nodes.nodes import hiresfix_tiled as hires
from tests.test_moss_hiresfix_integration import make_model, settings


@pytest.fixture
def color_pipeline(monkeypatch):
    colors = torch.tensor([[.25, .40, .55], [.60, .35, .20]])
    image = colors[:, None, None, :].expand(2, 24, 32, 3).clone()
    upscaled = image.repeat_interleave(2, 1).repeat_interleave(2, 2)
    upscaled += torch.tensor([.08, -.04, .05])
    rows = torch.arange(48)[:, None]
    columns = torch.arange(64)[None, :]
    texture = ((rows + columns) % 2).float().mul(.05).sub(.025)
    refined = upscaled + .07 + texture[None, :, :, None]
    calls = []

    def upscale_model(model, pixels):
        assert pixels is image
        return (upscaled,)

    class FakeUSDU:
        def upscale(self, pixels, *args):
            assert pixels is upscaled
            calls.append(pixels)
            return (refined,)

    monkeypatch.setattr(hires.ImageUpscaleWithModel, "execute", upscale_model)
    monkeypatch.setitem(hires.nodes.NODE_CLASS_MAPPINGS, "UltimateSDUpscaleNoUpscale", FakeUSDU)
    monkeypatch.setattr(hires.comfy.utils, "PROGRESS_BAR_ENABLED", False)
    monkeypatch.setattr(hires.comfy.model_management, "get_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(hires.comfy.model_management, "intermediate_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(hires.comfy.model_management, "intermediate_dtype", lambda: torch.float32)
    values = settings(image, make_model(8), SimpleNamespace(spacial_compression_encode=lambda: 8))
    values.update(use_reference_latent=False, use_differential_diffusion=False)
    return SimpleNamespace(values=values, image=image, upscaled=upscaled, refined=refined,
                           colors=colors, calls=calls)


@pytest.mark.parametrize("controls", [
    {},
    {"color_correction": "none", "color_strength": 1.0},
    {"color_correction": "wavelet", "color_strength": 0.0},
], ids=["legacy_omitted", "none", "zero_strength"])
def test_disabled_color_correction_preserves_exact_outputs(monkeypatch, color_pipeline, controls):
    def unexpected_correction(*args, **kwargs):
        pytest.fail("Disabled color correction must not process the images")

    monkeypatch.setattr(ColorTransfer, "execute", unexpected_correction)
    pipeline = color_pipeline
    result, upscaled, seed = hires.OnekoHiResFixTiled().hiresfix(**pipeline.values, **controls)

    assert result is pipeline.refined
    assert upscaled is pipeline.upscaled
    assert seed == pipeline.values["seed"]
    assert len(pipeline.calls) == 1


def test_wavelet_restores_each_original_color_without_losing_refined_texture(color_pipeline):
    pipeline = color_pipeline
    originals = [tensor.clone() for tensor in (pipeline.image, pipeline.upscaled, pipeline.refined)]

    result, upscaled, seed = hires.OnekoHiResFixTiled().hiresfix(
        **pipeline.values, color_correction="wavelet", color_strength=1.0,
    )

    assert result.shape == (2, 48, 64, 3)
    assert result.dtype == torch.float32 and result.device.type == "cpu"
    assert torch.isfinite(result).all()
    torch.testing.assert_close(result.mean(dim=(1, 2)), pipeline.colors, rtol=0, atol=1e-6)
    # A central checkerboard edge survives; a resize of the original would be flat.
    torch.testing.assert_close(
        result[:, 24, 32] - result[:, 24, 33],
        pipeline.refined[:, 24, 32] - pipeline.refined[:, 24, 33],
        rtol=0, atol=1e-6,
    )
    assert (result[:, 24, 32] - result[:, 24, 33]).abs().min() > .04
    assert upscaled is pipeline.upscaled
    assert seed == pipeline.values["seed"]
    assert len(pipeline.calls) == 1
    for actual, original in zip((pipeline.image, pipeline.upscaled, pipeline.refined), originals):
        torch.testing.assert_close(actual, original, rtol=0, atol=0)


def test_partial_wavelet_strength_blends_the_complete_refined_image(color_pipeline):
    pipeline = color_pipeline
    node = hires.OnekoHiResFixTiled()
    corrected, _, _ = node.hiresfix(**pipeline.values, color_correction="wavelet", color_strength=1.0)
    partial, upscaled, seed = node.hiresfix(
        **pipeline.values, color_correction="wavelet", color_strength=.5,
    )

    assert partial.shape == pipeline.refined.shape
    torch.testing.assert_close(partial, (pipeline.refined + corrected) * .5, rtol=0, atol=1e-6)
    torch.testing.assert_close(
        partial.mean(dim=(1, 2)),
        (pipeline.refined.mean(dim=(1, 2)) + pipeline.colors) * .5,
        rtol=0, atol=1e-6,
    )
    assert not torch.equal(partial, pipeline.refined)
    assert not torch.equal(partial, corrected)
    assert upscaled is pipeline.upscaled and seed == pipeline.values["seed"]
    assert len(pipeline.calls) == 2
