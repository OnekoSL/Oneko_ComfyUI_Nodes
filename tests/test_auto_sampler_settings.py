import json
import math
from pathlib import Path
import struct
from types import SimpleNamespace

import comfy.model_sampling
from comfy_execution.graph import get_input_info
from comfy_execution.validation import validate_node_input
from comfy_extras.nodes_custom_sampler import BasicScheduler, CFGGuider, KSamplerSelect
from comfy_extras.nodes_model_advanced import ModelSamplingAuraFlow
import nodes as core
import pytest
import torch

import Oneko_ComfyUI_Nodes as package
from Oneko_ComfyUI_Nodes.nodes import auto_sampler_settings as auto
from Oneko_ComfyUI_Nodes.nodes.noise_sampler_core import sigmas_for_step_range


Node = auto.OnekoAutoSamplerSettings


@pytest.fixture(autouse=True)
def factory_settings(tmp_path, monkeypatch):
    monkeypatch.setattr(auto.database, "database_path", lambda: tmp_path / "empty_model_database.json")


def model(arch="anima", path=None):
    config = SimpleNamespace(unet_config={"image_model": arch})
    factory = (None, (str(path), {})) if path is not None else None
    return SimpleNamespace(model=SimpleNamespace(model_config=config), cached_patcher_init=factory)


def header(path, **metadata):
    data = json.dumps({"__metadata__": metadata}).encode()
    path.write_bytes(struct.pack("<Q", len(data)) + data)
    return path


@pytest.mark.parametrize("arch, name, turbo, expected, shift", [
    ("anima", "Anima-base-v1.0", False, ("res_2m_ode", "sonar_euler", "beta57", 36, 4.5, 22), 3),
    ("anima", "TestTurboAllInOne", True, ("euler", "euler", "simple", 10, 1, 6), 3),
    ("moss_image", "MOSS-SFT", False, ("res_2m_ode", "sonar_euler", "simple", 30, 3, 18), 5),
    ("moss_image", "moss-TURBO", True, ("euler", "euler", "simple", 8, 1, 5), 5),
    ("krea2", "krea2", True, ("euler", "euler", "simple", 8, 1, 5), math.exp(1.15)),
    ("krea2", "Krea2RawV1", False, ("euler", "euler", "simple", 52, 4.5, 31), math.exp(1.15)),
    ("krea2", "Krea2-non-Turbo", False, ("euler", "euler", "simple", 52, 4.5, 31), math.exp(1.15)),
])
def test_dual_profiles(monkeypatch, arch, name, turbo, expected, shift):
    monkeypatch.setattr(auto.comfy.samplers.KSampler, "SAMPLERS", ["euler", "res_2m_ode", "sonar_euler"])
    result = Node().settings(model(arch), model_name=name + ".safetensors")
    assert result[:6] == expected
    assert result[6:8] == (shift, turbo)
    info = json.loads(result[8])
    assert info["Datei"] == name + ".safetensors"
    assert info["Variante"] == ("Turbo" if turbo else "Standard")
    assert info["Sampler"] == list(expected[:2])
    assert info["Steps"] == result[3]
    assert info["Wechsel"] == result[5]


@pytest.mark.parametrize("arch, steps, cfg", [("anima", 36, 4.5), ("moss_image", 25, 2.5)])
def test_core_sampler_and_missing_extensions(monkeypatch, arch, steps, cfg):
    result = Node().settings(model(arch), profile="Core (1 Phase)")
    assert result[:6] == ("er_sde", "er_sde", "simple", steps, cfg, steps)
    assert KSamplerSelect.execute(result[0]).result[0] is not None
    monkeypatch.setattr(auto.comfy.samplers.KSampler, "SAMPLERS", ["euler"])
    monkeypatch.setattr(auto.comfy.samplers.KSampler, "SCHEDULERS", ["simple"])
    result = Node().settings(model(arch))
    assert result[:3] == ("euler", "euler", "simple")
    assert json.loads(result[-1])["Fehlende Sampler"] == ["res_2m_ode", "sonar_euler"]


def test_priority_and_loader_path(tmp_path):
    path = header(tmp_path / "My-Turbo.safetensors", is_turbo="false")
    loaded = model(path=path)
    rules = "bad input\nMy.safetensors = turbo\nMY-TURBO.SAFETENSORS = Turbo"
    assert Node().settings(loaded, model_name="other.safetensors")[7] is False
    result = Node().settings(loaded, rules=rules)
    assert result[7] is True and json.loads(result[8])["Erkennung"] == "Dateiregel"
    assert Node().settings(loaded, rules=rules, mode="Standard")[7] is False
    assert Node().settings(loaded, mode="Turbo")[7] is True
    assert loaded.cached_patcher_init == (None, (str(path), {}))


def test_filename_fallback_and_folder_restrictions(tmp_path, monkeypatch):
    path = header(tmp_path / "book.safetensors", **{"modelspec.title": "Anima Turbo"})
    calls = []

    def lookup(folder, name):
        calls.append((folder, name))
        if folder == "checkpoints":
            return str(path)

    monkeypatch.setattr(auto.folder_paths, "get_full_path", lookup)
    result = Node().settings(object(), model_name=r"ANIMA\book.safetensors")
    assert result[7] and result[3] == 10
    assert calls == [("diffusion_models", "ANIMA/book.safetensors"), ("checkpoints", "ANIMA/book.safetensors")]
    calls.clear()
    for bad in ("/other.safetensors", "x:/other.safetensors", r"models\..\outside.safetensors", None):
        Node().settings(model(), model_name=bad)
    assert not calls


def saved(source, loader=None):
    return json.dumps({
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": source}},
        "2": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["1", 0], **(loader or {})}},
        "3": {"class_type": "ModelSave", "inputs": {"model": ["2", 0], "filename_prefix": "Turbo"}},
        "4": {"class_type": "UNETLoader", "inputs": {"unet_name": "turbo.safetensors"}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"text": "turbo"}},
    })


@pytest.mark.parametrize("source, loader, expected, reason", [
    ("anima-turbo-v1.2b", {}, True, "anima-turbo-v1.2b"),
    ("anima-base", {"lora_name": "Turbo", "strength_model": 0.35}, False, "Teilstärke"),
    ("anima-base", {"lora_name": "Turbo", "strength_model": 0}, False, "anima-base"),
    ("anima-base", {"lora_1": {"on": False, "lora": "Turbo", "strength": 1}}, False, "anima-base"),
    ("anima-base", {"lora_1": {"on": True, "lora": "Turbo", "strength": 1}}, True, "Turbo"),
    ("anima-base", {"loras": {"__value__": [{"active": True, "name": "Turbo", "strength": "1.0"}]}}, True, "Turbo"),
    ("turbo/ordinary", {}, False, "Annahme"),
])
def test_only_saved_sources_count(tmp_path, source, loader, expected, reason):
    path = header(tmp_path / "book.safetensors", prompt=saved(source, loader), workflow="turbo")
    result = Node().settings(model(path=path))
    assert result[7] is expected
    assert reason in json.loads(result[8])["Erkennung"]


def test_local_source_is_bounded_to_one_neighbor_header(tmp_path):
    child = header(tmp_path / "child.safetensors", prompt=saved("book.safetensors"))
    book = header(tmp_path / "book.safetensors", prompt=saved("anima-turbo-v1.safetensors"))
    result = Node().settings(model(path=child))
    assert result[7] and "lokale Quelle book.safetensors" in json.loads(result[8])["Erkennung"]
    header(tmp_path / "grandparent.safetensors", is_turbo="true")
    header(book, prompt=saved("grandparent.safetensors"))
    assert not Node().settings(model(path=child))[7]
    assert auto._nearby_source(child, "../book.safetensors") == (None, "")
    assert auto._nearby_source(child, "child.safetensors") == (None, "")
    assert auto._nearby_source(child, "book.safetensors:extra.safetensors") == (None, "")


@pytest.mark.parametrize("weights, turbo", [("1,0", False), ("0,1.0", True), ("0,0.2", False), ("1", False)])
def test_merged_lora_paths_are_paired_with_their_own_weights(tmp_path, weights, turbo):
    path = header(tmp_path / "book.safetensors", lora_paths="style.safetensors | Turbo.safetensors",
                  lora_multipliers=weights)
    assert Node().settings(model(path=path))[7] is turbo


def test_merged_sources_and_zero_weights():
    graph = json.loads(saved("anima-base"))
    inputs = {"model1": ["1", 0], "model2": ["4", 0], "ratio": 0.6}
    graph["2"] = {"class_type": "ModelMergeSimple", "inputs": inputs}
    assert auto._saved_variant(json.dumps(graph)) == (None, "gemischte Modellquellen")
    inputs["ratio"] = 0
    assert auto._saved_variant(json.dumps(graph))[0] is True
    inputs["ratio"] = 1
    assert auto._saved_variant(json.dumps(graph))[0] is False
    inputs["model1"] = ["2", 0]
    assert auto._saved_variant(json.dumps(graph))[0] is None
    inputs.update(model1=["1", 0], ratio=0.5)
    graph["1"]["inputs"]["unet_name"] = "book.safetensors"
    graph["4"]["inputs"]["unet_name"] = "other.safetensors"
    assert auto._saved_variant(json.dumps(graph)) == (None, "gemischte Modellquellen")


@pytest.mark.parametrize("value", [b"", b"invalid", struct.pack("<Q", 2**32), struct.pack("<Q", 3) + b"bad"])
def test_invalid_or_excessive_header_does_not_stop_a_batch(tmp_path, value):
    path = tmp_path / "broken.safetensors"
    path.write_bytes(value)
    result = Node().settings(model("krea2", path))
    assert result[7] and "Annahme" in json.loads(result[-1])["Erkennung"]
    assert Node().settings(object())[3:6] == (25, 4.0, 15)


@pytest.mark.parametrize("arch", ["anima", "moss_image", "krea2"])
def test_core_schedule_and_oneko_step_split(arch):
    first, second, scheduler, steps, _, switch, shift, *_ = Node().settings(model(arch))
    flow = comfy.model_sampling.ModelSamplingDiscreteFlow()
    flow.set_parameters(shift=shift, multiplier=1.0)
    patcher = SimpleNamespace(get_model_object=lambda _: flow)
    sigmas = BasicScheduler.execute(patcher, scheduler, steps, 1.0).result[0]
    a, skip_a = sigmas_for_step_range(sigmas, end_at_step=switch, return_with_leftover_noise="enable")
    b, skip_b = sigmas_for_step_range(sigmas, start_at_step=switch)
    assert not skip_a and not skip_b and len(sigmas) == steps + 1
    assert a[-1] == b[0] and b[-1] == 0
    assert torch.equal(torch.cat((a[:-1], b)), sigmas)
    if arch == "krea2":
        native = comfy.model_sampling.ModelSamplingFlux()
        torch.testing.assert_close(sigmas, comfy.samplers.calculate_sigmas(native, scheduler, steps))
        assert KSamplerSelect.execute(first).result[0] and second == first


def test_legacy_and_core_widget_compatibility():
    for index, target, key in [
        (0, KSamplerSelect, "sampler_name"), (1, KSamplerSelect, "sampler_name"),
        (2, BasicScheduler, "scheduler"), (3, BasicScheduler, "steps"), (4, CFGGuider, "cfg"),
        (6, ModelSamplingAuraFlow, "shift"), (8, package.NODE_CLASS_MAPPINGS["OnekoJSONView"], "text"),
        (0, core.KSampler, "sampler_name"), (2, core.KSampler, "scheduler"),
        (3, core.KSampler, "steps"), (4, core.KSampler, "cfg"),
    ]:
        assert validate_node_input(Node.RETURN_TYPES[index], get_input_info(target, key)[0])


def test_example_connects_real_inputs_and_both_phases():
    path = Path(package.__file__).parent / "examples" / "oneko_auto_sampler_settings.json"
    graph = json.loads(path.read_text(encoding="utf-8"))
    nodes = {n["id"]: n for n in graph["nodes"]}
    classes = {**core.NODE_CLASS_MAPPINGS, **package.NODE_CLASS_MAPPINGS}
    classes.update({c.__name__: c for c in (KSamplerSelect, BasicScheduler, CFGGuider, ModelSamplingAuraFlow)})
    links = {}
    for _, src, out, dst, slot, _ in graph["links"]:
        source, target = nodes[src], nodes[dst]
        name = target["inputs"][slot]["name"]
        output = classes[source["type"]].RETURN_TYPES[out]
        assert validate_node_input(output, get_input_info(classes[target["type"]], name)[0])
        assert source["order"] < target["order"]
        links[dst, name] = (src, out)
    assert links[5, "model"] == links[6, "model"] == (1, 0)
    assert links[5, "model_name"] == (1, 5)
    assert links[11, "sigmas"] == links[12, "sigmas"] == (8, 0)
    assert links[11, "end_at_step"] == links[12, "start_at_step"] == (5, 5)
    assert links[12, "latent_image"] == (11, 0)
    assert links[12, "noise_seed"] == (11, 2)
    assert links[15, "text"] == (5, 8)
    assert nodes[11]["widgets_values"][0] and nodes[11]["widgets_values"][9] == "enable"
    assert not nodes[12]["widgets_values"][0] and nodes[12]["widgets_values"][9] == "disable"
