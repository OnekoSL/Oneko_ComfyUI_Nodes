"""Curated Oneko nodes for ComfyUI."""

from functools import partial

import comfy.samplers

from .nodes import (
    ace_song_timeline_conditioning,
    ace_song_variation_director,
    audio_timeline_mixer,
    audio_timeline_modular,
    auto_sampler_settings,
    checkpoint_cycler_loader,
    clip_sculpt_text_encode,
    conditioning_token_randomize,
    conditioning_tools,
    diffusion_clip_vae_cycler_loader,
    dit_block_noise_patch,
    empty_latent_aspect_ratio,
    hiresfix_tiled,
    incrementing_int_string,
    json_view,
    load_image_with_subfolders,
    minimax_h3_prompt_builder,
    model_weight_randomize,
    noise_profile_cycler,
    ollama_clip_loader,
    ollama_hero_portrait,
    ollama_prompt_refiner,
    ollama_reference_prompt,
    ollama_regional_conditioning,
    ollama_verse_maker,
    ollama_video_prompt_refiner,
    ollama_vision_captioner,
    pixel_anchored_remaster,
    random_vocab_string_list,
    regional_prompt_encoder,
    regional_sculpt_prompt_encoder,
    regional_split_regions,
    save_image,
    t5_equal_length_balancer,
    t5_sculpt_equal_length_balancer,
    unet_block_noise_patch,
    universal_noise_sampler,
    wan22_video_toolkit,
)

WEB_DIRECTORY = "./web"

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}

for module in (
    ace_song_timeline_conditioning,
    ace_song_variation_director,
    audio_timeline_mixer,
    audio_timeline_modular,
    auto_sampler_settings,
    checkpoint_cycler_loader,
    clip_sculpt_text_encode,
    conditioning_token_randomize,
    conditioning_tools,
    diffusion_clip_vae_cycler_loader,
    dit_block_noise_patch,
    empty_latent_aspect_ratio,
    hiresfix_tiled,
    incrementing_int_string,
    json_view,
    load_image_with_subfolders,
    minimax_h3_prompt_builder,
    model_weight_randomize,
    noise_profile_cycler,
    ollama_clip_loader,
    ollama_hero_portrait,
    ollama_prompt_refiner,
    ollama_reference_prompt,
    ollama_regional_conditioning,
    ollama_verse_maker,
    ollama_video_prompt_refiner,
    ollama_vision_captioner,
    pixel_anchored_remaster,
    random_vocab_string_list,
    regional_prompt_encoder,
    regional_sculpt_prompt_encoder,
    regional_split_regions,
    save_image,
    t5_equal_length_balancer,
    t5_sculpt_equal_length_balancer,
    unet_block_noise_patch,
    universal_noise_sampler,
    wan22_video_toolkit,
):
    duplicate_ids = NODE_CLASS_MAPPINGS.keys() & module.NODE_CLASS_MAPPINGS.keys()
    if duplicate_ids:
        raise RuntimeError(f"Duplicate Oneko node IDs: {sorted(duplicate_ids)}")
    NODE_CLASS_MAPPINGS.update(module.NODE_CLASS_MAPPINGS)
    NODE_DISPLAY_NAME_MAPPINGS.update(module.NODE_DISPLAY_NAME_MAPPINGS)

def _register_beta57():
    samplers = comfy.samplers
    if "beta57" not in samplers.SCHEDULER_HANDLERS:
        samplers.SCHEDULER_HANDLERS["beta57"] = samplers.SchedulerHandler(
            partial(samplers.beta_scheduler, alpha=0.5, beta=0.7), use_ms=True
        )
    if "beta57" not in samplers.SCHEDULER_NAMES:
        samplers.SCHEDULER_NAMES.append("beta57")


_register_beta57()

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
