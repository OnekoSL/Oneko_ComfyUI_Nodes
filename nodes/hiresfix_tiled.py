import logging
import math

import torch
import torch.nn.functional as F

import comfy.sample
import comfy.samplers
import comfy.utils
import nodes
from comfy.patcher_extension import WrappersMP
from comfy_extras.nodes_differential_diffusion import DifferentialDiffusion
from comfy_extras.nodes_edit_model import ReferenceLatent
from comfy_extras.nodes_post_processing import ColorTransfer
from comfy_extras.nodes_upscale_model import ImageUpscaleWithModel
from nodes import VAEEncode

from .noise_sampler_core import NOISE_TYPES, UNIVERSAL_NOISE_PROFILES, make_noise_generator


def _combo_default(options, preferred):
    return preferred if preferred in options else options[0]


class OnekoHiResFixTiled:
    @classmethod
    def INPUT_TYPES(cls):
        samplers = comfy.samplers.KSampler.SAMPLERS
        schedulers = comfy.samplers.KSampler.SCHEDULERS
        return {
            "required": {
                "image": ("IMAGE",),
                "upscale_model": ("UPSCALE_MODEL",),
                "model": ("MODEL",),
                "positive": ("CONDITIONING",),
                "negative": ("CONDITIONING",),
                "vae": ("VAE",),
                "seed": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 0xffffffffffffffff,
                        "control_after_generate": True,
                        "tooltip": "Seed used by the tiled img2img refinement.",
                    },
                ),
                "steps": ("INT", {"default": 20, "min": 1, "max": 10000, "step": 1}),
                "cfg": ("FLOAT", {"default": 3.5, "min": 0.0, "max": 100.0, "step": 0.1}),
                "sampler_name": (
                    samplers,
                    {"default": _combo_default(samplers, "res_2s")},
                ),
                "scheduler": (
                    schedulers,
                    {"default": _combo_default(schedulers, "beta57")},
                ),
                "denoise": ("FLOAT", {"default": 0.4, "min": 0.0, "max": 1.0, "step": 0.01}),
                "tile_width": ("INT", {"default": 1024, "min": 64, "max": 8192, "step": 8}),
                "tile_height": ("INT", {"default": 1024, "min": 64, "max": 8192, "step": 8}),
                "mask_blur": ("INT", {"default": 64, "min": 0, "max": 64, "step": 1}),
                "tile_padding": ("INT", {"default": 192, "min": 0, "max": 8192, "step": 8}),
                "use_reference_latent": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Experimental extra reference conditioning, not ordinary img2img image preservation. Requires a checkpoint trained for compatible references. With factor-16 VAEs, uses the full upscaled image; smaller tiles do not reduce its reference memory.",
                    },
                ),
                "use_differential_diffusion": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Patch the model with Differential Diffusion. Progressive masking requires a sampler noise_mask, which USDU 1.7.2 does not supply here.",
                    },
                ),
                "differential_strength": (
                    "FLOAT",
                    {"default": 0.7, "min": 0.0, "max": 1.0, "step": 0.01},
                ),
                "tiled_decode": ("BOOLEAN", {"default": True}),
                "batch_size": ("INT", {"default": 1, "min": 1, "max": 4096, "step": 1}),
                "noise_device": (
                    ["auto", "cpu", "cuda"],
                    {
                        "default": "auto",
                        "tooltip": "auto uses CPU for ComfyUI-core-like reproducibility. cuda falls back to CPU when unavailable.",
                    },
                ),
                "noise_type": (
                    NOISE_TYPES,
                    {
                        "default": "gaussian",
                        "tooltip": "Used only when noise_profile is gaussian. Set both noise_type and noise_profile to gaussian, with auto device and strength 1.0, for ComfyUI core noise.",
                    },
                ),
                "noise_strength": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.0,
                        "max": 5.0,
                        "step": 0.01,
                        "tooltip": "Multiplier applied to generated tile noise.",
                    },
                ),
                "noise_profile": (
                    UNIVERSAL_NOISE_PROFILES,
                    {
                        "default": "gaussian",
                        "tooltip": "A non-gaussian profile overrides noise_type. gaussian delegates to noise_type; set both to gaussian for ordinary Gaussian noise.",
                    },
                ),
                "detail_bias": (
                    "FLOAT",
                    {
                        "default": 0.35,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.01,
                        "tooltip": "Affects gaussian_detail and composite tile noise profiles such as illustrious_* and pony_v7_*.",
                    },
                ),
            },
            "optional": {
                "color_correction": (
                    ["none", "wavelet"],
                    {
                        "default": "none",
                        "tooltip": "wavelet restores broad colors and lighting from the original input after all tiles are combined, keeping refined fine detail. Processes each full output image; requires ComfyUI 0.47.0 or newer.",
                    },
                ),
                "color_strength": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.01,
                        "tooltip": "Wavelet color correction strength: 0 leaves the refined image unchanged; 1 fully restores the input's broad colors and lighting.",
                    },
                ),
                "seamless_mode": (
                    ["off", "x", "y", "xy"],
                    {"default": "off", "tooltip": "Preserve repeating textures across left/right (x), top/bottom (y), or both edges. Uses extra tiles. Start with a tileable image."},
                ),
                "seamless_padding": (
                    "INT", {"default": 128, "min": 8, "max": 1024, "step": 8,
                            "tooltip": "Context from the opposite edge, per side in output pixels. Independent of tile_padding."},
                ),
                "seamless_blend": (
                    "INT", {"default": 64, "min": 1, "max": 1024, "step": 1,
                            "tooltip": "Crossfade distance on each side of the join, limited to available context and half the image."},
                ),
            },
        }

    RETURN_TYPES = ("IMAGE", "IMAGE", "INT")
    RETURN_NAMES = ("image", "upscaled_image", "seed")
    FUNCTION = "hiresfix"
    CATEGORY = "Oneko/06 Image/Upscale"
    DESCRIPTION = "Model upscale and Ultimate SD Upscale refinement with optional seamless texture edges, wavelet color correction, ReferenceLatent and DifferentialDiffusion."

    def hiresfix(
        self,
        image,
        upscale_model,
        model,
        positive,
        negative,
        vae,
        seed,
        steps,
        cfg,
        sampler_name,
        scheduler,
        denoise,
        tile_width,
        tile_height,
        mask_blur,
        tile_padding,
        use_reference_latent,
        use_differential_diffusion,
        differential_strength,
        tiled_decode,
        batch_size,
        noise_device="auto",
        noise_type="gaussian",
        noise_strength=1.0,
        noise_profile="gaussian",
        detail_bias=0.35,
        color_correction="none",
        color_strength=1.0,
        seamless_mode="off",
        seamless_padding=128,
        seamless_blend=64,
    ):
        if seamless_mode not in ("off", "x", "y", "xy"):
            raise ValueError("Invalid seamless_mode. Choose off, x, y or xy.")
        compression = int(vae.spacial_compression_encode())
        if compression == 16 and any(
            metadata.get("reference_latents")
            for conditioning in (positive, negative) for _, metadata in conditioning
        ):
            raise ValueError(
                "HiResFix Tiled cannot safely crop external reference_latents with a factor-16 VAE "
                "through Ultimate SD Upscale. Remove external references for ordinary img2img. "
                "Use this node's full-image reference option only with a reference-compatible checkpoint."
            )
        alignment = math.lcm(8, compression)
        tile_width = math.ceil((tile_width + tile_padding) / alignment) * alignment - tile_padding
        tile_height = math.ceil((tile_height + tile_padding) / alignment) * alignment - tile_padding
        seamless = seamless_mode != "off"
        if seamless:
            axes = ("y" in seamless_mode, "x" in seamless_mode)
            upscaled_image = _upscale_texture(upscale_model, image, axes, seamless_padding)
            height, width = upscaled_image.shape[1:3]
            pads = tuple(min(seamless_padding, size // 2) if active else 0
                         for active, size in zip(axes, (height, width)))
            canvas = _wrap_image(upscaled_image, pads, alignment)
            positive = _texture_conditioning(positive, pads, (height, width), alignment)
            negative = _texture_conditioning(negative, pads, (height, width), alignment)
            # USDU crops reference_latents to the first region in each tile batch.
            if batch_size > 1 and ((compression == 8 and use_reference_latent) or any(
                meta.get("reference_latents") or "mask" in meta for cond in (positive, negative) for _, meta in cond
            )):
                logging.warning("Oneko HiResFix: sampling one tile at a time for aligned seamless references.")
                batch_size = 1
        else:
            upscaled_image = _first_output(ImageUpscaleWithModel.execute(upscale_model, image))
            canvas = upscaled_image

        work_model = model
        if use_differential_diffusion:
            work_model = _first_output(DifferentialDiffusion.execute(work_model, differential_strength))

        work_positive = positive
        full_image_reference = None
        if use_reference_latent:
            latent = _first_output(VAEEncode().encode(vae, canvas))
            if compression == 16:
                # USDU crops references with a fixed factor 8 and only the first
                # tile region. Attach our full-image reference after that crop.
                full_image_reference = latent
            else:
                work_positive = _first_output(ReferenceLatent.execute(work_positive, latent))

        usdu_class = _load_ultimate_sd_upscale_no_upscale()
        usdu_node = usdu_class()
        resolved_noise_profile = _resolve_noise_profile(noise_type, noise_profile)
        tile_sample = _make_usdu_sampling_wrapper(
            noise_device,
            resolved_noise_profile,
            noise_strength,
            detail_bias,
            reference_latent=full_image_reference,
            warn_missing_noise_mask=use_differential_diffusion,
        )
        work_model = _with_tile_sampling(work_model, tile_sample)
        try:
            final_image = _first_output(
                usdu_node.upscale(
                    canvas,
                    work_model,
                    work_positive,
                    negative,
                    vae,
                    seed,
                    steps,
                    cfg,
                    sampler_name,
                    scheduler,
                    denoise,
                    "Linear",
                    tile_width,
                    tile_height,
                    mask_blur,
                    tile_padding,
                    "None",
                    1.0,
                    8,
                    64,
                    16,
                    True,
                    tiled_decode,
                    batch_size,
                )
            )
        finally:
            if tile_sample.missing_noise_mask:
                # USDU suppresses root logging during its tile loop. Report only
                # after it restores logging, once for this whole invocation.
                logging.warning(
                    "Oneko HiResFix: Ultimate SD Upscale supplied no noise_mask; "
                    "Differential Diffusion cannot apply progressive masking to these tiles. "
                    "USDU still composites the decoded tiles with its pixel-space masks."
                )

        if seamless:
            final_image = _fold_texture(final_image, (height, width), pads, seamless_blend)

        if color_correction == "wavelet" and color_strength != 0:
            reference = image
            if seamless:
                # The five dilated wavelet filters reach 1+2+4+8+16 pixels.
                # Pad before resizing the reference to preserve pixel alignment.
                scale = height // image.size(1)
                ref_pads = tuple(math.ceil(32 / scale) if active else 0 for active in axes)
                reference = _wrap_image(image, ref_pads)
                dy, dx = (p * scale for p in ref_pads)
                final_image = _wrap_image(final_image, (dy, dx))
            final_image = _first_output(ColorTransfer.execute(
                final_image, reference, "wavelet", {"source_stats": "per_frame"}, color_strength,
            ))
            if seamless:
                final_image = final_image[:, dy:dy + height, dx:dx + width].contiguous()

        return (final_image, upscaled_image, seed)


def _wrap_image(image, pads, alignment=1):
    # USDU rounds its canvas to multiples of eight. Align the far edges
    # without shifting the original or stretching non-periodic axes.
    for dim, pad in enumerate(pads, start=1):
        size = image.size(dim)
        extra = -(size + 2 * pad) % alignment
        if pad or extra:
            idx = torch.arange(-pad, size + pad + extra, device=image.device)
            image = image.index_select(dim, idx % size if pad else idx.clamp_max(size - 1))
    return image


def _texture_conditioning(conditioning, pads, sizes, alignment):
    result = []
    for embedding, metadata in conditioning:
        meta = metadata.copy()
        if "mask" in meta:
            mask = F.interpolate(meta["mask"].unsqueeze(1), size=sizes, mode="bilinear", align_corners=False)
            meta["mask"] = _wrap_image(mask.squeeze(1), pads, alignment)
        if meta.get("reference_latents"):
            # Only the factor-8 USDU reference path reaches here.
            if any(n % 8 for n in (*sizes, *pads)):
                raise ValueError("Seamless external references need dimensions and padding divisible by 8.")
            refs = []
            for ref in meta["reference_latents"]:
                latent = ref.squeeze(2) if ref.ndim == 5 else ref
                latent = F.interpolate(latent, size=tuple(n // 8 for n in sizes), mode="bilinear", align_corners=False)
                latent = _wrap_image(latent.movedim(1, -1), tuple(p // 8 for p in pads)).movedim(-1, 1)
                refs.append(latent.unsqueeze(2) if ref.ndim == 5 else latent)
            meta["reference_latents"] = refs
        if any(key in meta for key in ("area", "gligen", "control")):
            logging.warning("Oneko HiResFix: spatial conditioning may shift on the extended seamless canvas. Use a mask for precise placement.")
        result.append([embedding, meta])
    return result


def _upscale_texture(model, image, axes, padding):
    scale = getattr(model, "scale", 1)
    context = math.ceil(padding / (8 * scale)) * 8
    py, px = (min(size, context) if active else 0 for active, size in zip(axes, image.shape[1:3]))
    padded = _wrap_image(image, (py, px))
    result = _first_output(ImageUpscaleWithModel.execute(model, padded))
    scale, remainder = divmod(result.size(1), padded.size(1))
    if not scale or remainder or result.size(2) != scale * padded.size(2):
        raise ValueError("Seamless HiResFix needs an upscaler with an integer scale on both axes.")
    y, x = py * scale, px * scale
    return result[:, y:y + image.size(1) * scale, x:x + image.size(2) * scale].contiguous()


def _fold_texture(image, sizes, pads, blend):
    # Each edge occurs twice. Blend corresponding pixels, including the corners
    # on the second axis, instead of blurring or mirroring the image itself.
    for dim, (size, pad) in enumerate(zip(sizes, pads), start=1):
        radius = min(pad, blend)
        if not radius:
            image = image.narrow(dim, pad, size)
            continue
        start = pad - radius
        left = image.narrow(dim, start, 2 * radius)
        right = image.narrow(dim, start + size, 2 * radius)
        phase = (torch.arange(2 * radius, device=image.device) + 0.5) * (math.pi / (2 * radius))
        weight = (0.5 - 0.5 * phase.cos()).to(image.dtype)
        shape = [1] * image.ndim
        shape[dim] = 2 * radius
        overlap = torch.lerp(right, left, weight.reshape(shape))
        image = torch.cat((overlap.narrow(dim, radius, radius),
                           image.narrow(dim, pad + radius, size - 2 * radius),
                           overlap.narrow(dim, 0, radius)), dim=dim)
    return image.contiguous()


def _first_output(value):
    if hasattr(value, "args"):
        return value.args[0]
    return value[0]


def _resolve_noise_profile(noise_type, noise_profile):
    if noise_profile == "gaussian" and noise_type != "gaussian":
        return noise_type
    return noise_profile


def _make_usdu_sampling_wrapper(noise_device, noise_profile, noise_strength, detail_bias,
                                reference_latent=None, warn_missing_noise_mask=False):
    def sample(executor, noise, latent_image, sampler, sigmas, denoise_mask=None,
               callback=None, disable_pbar=False, seed=None, **kwargs):
        # USDU retains its native tile/conditioning crop and Core sigma planning.
        # Only this invocation's model supplies different noise to the sampler.
        noise = make_noise_generator(
            seed,
            noise_device,
            noise_profile,
            noise_strength,
            detail_bias,
        ).generate_noise({"samples": latent_image})

        if denoise_mask is None and warn_missing_noise_mask:
            sample.missing_noise_mask = True

        guider = executor.class_obj
        original_conds = guider.conds
        if reference_latent is not None:
            reference = reference_latent["samples"]
            # USDU batches image-major: all tile regions of image 0, then image 1.
            tile_count, remainder = divmod(latent_image.shape[0], reference.shape[0])
            if remainder or tile_count < 1:
                raise ValueError("HiResFix tile batch does not match the full-image reference batch.")
            if tile_count > 1:
                reference = reference.repeat_interleave(tile_count, dim=0)
            # OUTER_SAMPLE runs before prepare_sampling/process_conds. References
            # must be visible there for both conditioning and memory estimation.
            guider.conds = {
                **original_conds,
                "positive": [
                    {**cond, "reference_latents": list(cond.get("reference_latents", [])) + [reference]}
                    for cond in original_conds.get("positive", [])
                ],
            }
        try:
            return executor(noise, latent_image, sampler, sigmas, denoise_mask,
                            callback, disable_pbar, seed, **kwargs)
        finally:
            if reference_latent is not None:
                guider.conds = original_conds

    sample.missing_noise_mask = False
    return sample


def _with_tile_sampling(model, wrapper):
    patched = model.clone()
    options = patched.model_options.setdefault("transformer_options", {})
    wrappers = options.setdefault("wrappers", {})
    existing = wrappers.get(WrappersMP.OUTER_SAMPLE, {})
    key = "oneko_hiresfix_tiles"
    # Core merges ModelPatcher wrappers after transformer_options wrappers. Put
    # noise preparation first so existing wrappers can still modify its result.
    wrappers[WrappersMP.OUTER_SAMPLE] = {
        key: [wrapper, *existing.get(key, [])],
        **{name: callbacks for name, callbacks in existing.items() if name != key},
    }
    return patched


def _load_ultimate_sd_upscale_no_upscale():
    try:
        return nodes.NODE_CLASS_MAPPINGS["UltimateSDUpscaleNoUpscale"]
    except KeyError:
        raise ImportError(
            "UltimateSDUpscaleNoUpscale is not loaded. Install or enable "
            "ComfyUI_UltimateSDUpscale, then restart ComfyUI."
        ) from None


NODE_CLASS_MAPPINGS = {
    "OnekoHiResFixTiled": OnekoHiResFixTiled,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "OnekoHiResFixTiled": "HiResFix Tiled (Oneko)"
}
