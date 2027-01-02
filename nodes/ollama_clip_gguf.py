"""Bind GGUF language weights to ComfyUI's native image-conditioning encoders."""

from importlib import import_module

import torch
import comfy.model_management as mm
import comfy.sd
from comfy.supported_models_base import ClipTarget
import folder_paths
import nodes

from .ollama_clip_store import PROFILES, read_weights, reader_profile


def _backend():
    # Resolve at execution, after ComfyUI has registered all custom nodes. Reuse
    # the existing GGUF kernels, including its quantized weight patcher.
    loader = nodes.NODE_CLASS_MAPPINGS.get("CLIPLoaderGGUF")
    if loader is None:
        raise RuntimeError("Ollama CLIP benötigt ComfyUI-GGUF (city96). Bitte installieren oder aktivieren und ComfyUI neu starten.")
    plugin = import_module(loader.__module__)
    return plugin, import_module(plugin.__package__ + ".ops"), import_module(plugin.__package__ + ".dequant")


def _native(profile):
    if profile == "anima":
        from comfy.text_encoders.anima import AnimaTokenizer, AnimaTEModel
        return AnimaTokenizer, AnimaTEModel
    if profile == "moss_image":
        from comfy.text_encoders.moss_image import MOSSImageTokenizer, MOSSImageTEModel
        return MOSSImageTokenizer, MOSSImageTEModel
    if profile == "krea2":
        from comfy.text_encoders.krea2 import Krea2Tokenizer, Krea2TEModel
        return Krea2Tokenizer, Krea2TEModel
    raise ValueError(f"Unbekanntes Profil: {profile}")


def _group_values(rows):
    # Qwen3.5-9B: llama.cpp tiles the 32 value heads over 16 key heads.
    # ComfyUI uses adjacent pairs. Permute whole rows, including quantized rows.
    return rows.unflatten(0, (2, 16, -1)).transpose(0, 1).reshape_as(rows)


def _tile_output_input(module, args):
    # Q6_K blocks can straddle two heads. Permute activations instead of
    # unpacking and re-quantizing the columns of the output projection.
    x = args[0]
    return (x.unflatten(-1, (16, 2, 128)).transpose(-3, -2).reshape_as(x),)


def _assign(target, name, value):
    current = getattr(target, name)
    shape = (target.out_features, target.in_features) if current is None else current.shape
    if tuple(value.shape) != tuple(shape):
        raise ValueError(f"GGUF: {type(target).__name__}.{name} hat Form {tuple(value.shape)}, erwartet {tuple(shape)}.")
    setattr(target, name, torch.nn.Parameter(value, requires_grad=False))


class _Weights:
    def __init__(self, reader, ops, dequant):
        self.tensors = {t.name: t for t in reader.tensors}
        self.ops = ops
        self.dequant = dequant

    def get(self, name, order=None):
        tensor = self.tensors.get(name)
        if tensor is None:
            raise ValueError(f"GGUF: Erforderliches Textgewicht fehlt: {name}. Bitte ein passendes Qwen-Modell wählen.")
        shape = tuple(reversed(tensor.shape.tolist()))
        # Never hand out a writable view into an Ollama blob. Keep linear
        # projections packed and let ComfyUI-GGUF dequantize on the load device.
        data = torch.from_numpy(tensor.data.copy())
        if order == "v":
            data = _group_values(data)
        elif order == "qkv":
            data[4096:] = _group_values(data[4096:])
        if tensor.tensor_type.name in ("F32", "F16"):
            return data.view(shape).float()
        packed = self.ops.GGMLTensor(data, tensor_type=tensor.tensor_type, tensor_shape=torch.Size(shape))
        if len(shape) == 1 or tensor.tensor_type.name == "BF16":
            return self.dequant.dequantize_tensor(packed, dtype=torch.float32)
        return packed

    def embedding(self, module):
        # A real, indexable table is also needed by Oneko CLIP Sculpt. Decode
        # in chunks to avoid materializing a second vocabulary-sized tensor.
        t = self.tensors.get("token_embd.weight")
        if t is None or tuple(reversed(t.shape.tolist())) != tuple(module.weight.shape):
            raise ValueError("GGUF: Vokabular oder Embedding-Größe passt nicht zum Textencoder.")
        table = torch.empty(module.weight.shape, dtype=torch.float16, device="cpu")
        for start in range(0, len(table), 2048):
            mm.throw_exception_if_processing_interrupted()
            part = table[start:start + 2048]
            data = torch.from_numpy(t.data[start:start + len(part)].copy())
            packed = self.ops.GGMLTensor(data, tensor_type=t.tensor_type, tensor_shape=part.shape)
            part.copy_(self.dequant.dequantize_tensor(packed, dtype=table.dtype))
        _assign(module, "weight", table)

    def bind(self, model, moss):
        offset = 1.0 if moss else 0.0
        self.embedding(model.embed_tokens)
        _assign(model.norm, "weight", self.get("output_norm.weight") - offset)
        for index, block in enumerate(model.layers):
            mm.throw_exception_if_processing_interrupted()
            prefix = f"blk.{index}."
            def weight(name, order=None):
                return self.get(prefix + name + ".weight", order)

            _assign(block.input_layernorm, "weight", weight("attn_norm") - offset)
            _assign(block.post_attention_layernorm, "weight", weight("post_attention_norm" if moss else "ffn_norm") - offset)
            for key in ("up", "gate", "down"):
                _assign(getattr(block.mlp, key + "_proj"), "weight", weight("ffn_" + key))
            if hasattr(block, "linear_attn"):
                attn = block.linear_attn
                _assign(attn.in_proj_qkv, "weight", weight("attn_qkv", "qkv"))
                _assign(attn.in_proj_z, "weight", weight("attn_gate", "v"))
                _assign(attn.in_proj_a, "weight", weight("ssm_alpha", "v"))
                _assign(attn.in_proj_b, "weight", weight("ssm_beta", "v"))
                _assign(attn.out_proj, "weight", weight("ssm_out"))
                attn.out_proj.register_forward_pre_hook(_tile_output_input)
                _assign(attn, "A_log", (-self.get(prefix + "ssm_a", "v")).log())
                _assign(attn, "dt_bias", self.get(prefix + "ssm_dt.bias", "v"))
                _assign(attn.norm, "weight", weight("ssm_norm"))
                _assign(attn.conv1d, "weight", weight("ssm_conv1d", "qkv").unsqueeze(1))
            else:
                attn = block.self_attn
                for src, dst in (("q", "q"), ("k", "k"), ("v", "v"), ("output", "o")):
                    _assign(getattr(attn, dst + "_proj"), "weight", weight("attn_" + src))
                for key in ("q", "k"):
                    _assign(getattr(attn, key + "_norm"), "weight", weight("attn_" + key + "_norm") - offset)


def load_encoder(entry, device):
    plugin, ops, dequant = _backend()
    tokenizer, encoder = _native(entry.profile)
    if device == "gpu":
        load_device = mm.get_torch_device()
        if load_device.type == "cpu":
            raise RuntimeError("ComfyUI läuft ohne GPU. Bitte cpu oder auto wählen.")
    elif device == "cpu":
        load_device = torch.device("cpu")
    elif device == "auto":
        load_device = mm.text_encoder_device()
    else:
        raise ValueError(f"Ungültiges Gerät: {device}")

    reader = read_weights(entry.blob)
    if reader_profile(reader) != entry.profile:
        raise ValueError(f"GGUF-Architektur von {entry.tag} passt nicht zum Profil {entry.profile}.")
    weights = _Weights(reader, ops, dequant)

    class TextOps(ops.GGMLOps):
        class Embedding(ops.GGMLOps.Embedding):
            def forward_comfy_cast_weights(self, input, out_dtype=None):
                if (self.weight.device.type == "cpu" and input.device.type != "cpu"
                        and not self.weight_function and hasattr(self, "host_rows")):
                    return self.host_rows(input, out_dtype)
                return super().forward_comfy_cast_weights(input, out_dtype=out_dtype)

    def create(**params):
        te = encoder(**params)
        transformer = getattr(te, PROFILES[entry.profile][3]).transformer
        # Text conditioning never runs the vision tower or the vocabulary head.
        # Build on meta and attach only the weights the native encoder executes.
        if hasattr(transformer, "visual"):
            transformer.visual = None
        if hasattr(transformer.model, "lm_head"):
            transformer.model.lm_head = None
        weights.bind(transformer.model, entry.profile == "moss_image")
        for name, p in te.named_parameters():
            if p.is_meta:
                raise RuntimeError(f"GGUF: Unbelegtes Gewicht im ComfyUI-Textencoder: {name}")
        return te

    clip = comfy.sd.CLIP(
        ClipTarget(tokenizer, create),
        embedding_directory=folder_paths.get_folder_paths("embeddings"),
        model_options={
            "initial_device": torch.device("meta"),
            "load_device": load_device,
            "offload_device": torch.device("cpu"),
            "dtype": torch.float32,
            "custom_operations": TextOps,
        },
        disable_dynamic=True,
    )
    clip.patcher = plugin.GGUFModelPatcher.clone(clip.patcher)
    # All tensors have detached storage already. Avoid a full GPU round trip
    # for offloaded modules, particularly the 2 GB MOSS token table.
    clip.patcher.mmap_released = True
    return clip
