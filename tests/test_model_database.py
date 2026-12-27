import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from types import SimpleNamespace

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from comfy_execution.graph import ExecutionBlocker
import execution
import pytest

from Oneko_ComfyUI_Nodes.nodes import auto_sampler_settings as auto
from Oneko_ComfyUI_Nodes.nodes import model_database as db
from Oneko_ComfyUI_Nodes.nodes import model_database_routes as routes
from Oneko_ComfyUI_Nodes.nodes.checkpoint_cycler_loader import OnekoCheckpointCyclerLoader as Checkpoint
from Oneko_ComfyUI_Nodes.nodes.diffusion_clip_vae_cycler_loader import OnekoDiffusionClipVaeCyclerLoader as Diffusion


Auto = auto.OnekoAutoSamplerSettings
KEY = "diffusion_models/MOSS/new.safetensors"


@pytest.fixture(autouse=True)
def local_database(tmp_path, monkeypatch):
    path = tmp_path / "settings" / "model_database.json"
    monkeypatch.setattr(db, "database_path", lambda: path)
    monkeypatch.setattr(db.folder_paths, "get_folder_paths", lambda folder: [str(tmp_path / folder)])
    return path


def patcher(tmp_path, arch="moss_image", key=KEY):
    config = SimpleNamespace(unet_config={"image_model": arch})
    return SimpleNamespace(model=SimpleNamespace(model_config=config),
                           cached_patcher_init=(None, (str(tmp_path / key), {})))


def store(name=KEY, section="models", **fields):
    return db.save_entry(section, name, fields, db.fingerprint())


def loaded_model(tmp_path, arch="moss_image", key=KEY):
    path = tmp_path / key
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((2).to_bytes(8, "little") + b"{}")
    return patcher(tmp_path, arch, key)


def test_first_load_prefills_the_database_without_pinning_a_profile(tmp_path, local_database, monkeypatch):
    model = loaded_model(tmp_path)
    monkeypatch.setattr(auto.comfy.samplers.KSampler, "SAMPLERS", ["euler", "er_sde", "res_2m_ode", "sonar_euler"])
    loader_args = dict(sampler_mode="Automatisch", unet_name=r"MOSS\new.safetensors")
    fingerprints = Auto.IS_CHANGED(), Diffusion.IS_CHANGED(**loader_args)
    first = Auto().settings_with_info(model=model)
    assert json.loads(first["ui"]["oneko_sampling"][0])["Ersterkennung gespeichert"] is True
    saved = db.read_database()[0]
    assert saved["models"] == {} and saved["model_types"] == {}
    detected = saved["detected"][KEY]
    assert detected == {
        "model_type": "MOSS", "variant": "standard", "steps": 30, "cfg": 3.0, "shift": 5.0,
        "sampler_name": "res_2m_ode", "sampler_name_2": "sonar_euler", "scheduler": "simple",
        "switch_step": 18, "profile": "Oneko (2 Phasen)", "reason": "Annahme für MOSS (keine eindeutige Kennzeichnung)",
    }
    assert fingerprints == (Auto.IS_CHANGED(), Diffusion.IS_CHANGED(**loader_args))
    before = local_database.read_bytes()
    monkeypatch.setattr(db, "_write_database", lambda _: pytest.fail("Existing observation rewritten"))
    assert Auto().settings(model, profile="Core (1 Phase)")[3:6] == (25, 2.5, 25)
    assert Auto().settings(model, mode="Turbo")[3:6] == (8, 1.0, 5)
    assert before == local_database.read_bytes()


def test_existing_manual_entries_and_first_detection_are_independent(tmp_path, local_database):
    model = loaded_model(tmp_path)
    store("MOSS", "model_types", cfg=2.25)
    store(steps=35, shift=4.75)
    original = db.read_database()[0]
    assert Auto().settings(model)[3:7] == (35, 2.25, 21, 4.75)
    observed = db.read_database()[0]
    assert observed["models"] == original["models"] and observed["model_types"] == original["model_types"]
    assert observed["detected"][KEY]["steps"] == 30
    store(steps=19, cfg=0, switch_step=7, sampler_name="euler")
    manual = local_database.read_bytes()
    assert Auto().settings(model)[3:6] == (19, 0, 7)
    assert local_database.read_bytes() == manual
    db.save_entry("models", KEY, None, db.fingerprint())
    assert Auto().settings(model)[3:6] == (30, 2.25, 18)
    assert db.read_database()[0]["detected"] == observed["detected"]


def test_first_detection_ignores_workflow_forcing_and_handles_single_phase(tmp_path):
    key = "diffusion_models/ANIMA/ExampleTurbo.safetensors"
    model = loaded_model(tmp_path, "anima", key)
    result = Auto().settings(model, mode="Standard", profile="Core (1 Phase)", model_type="MOSS")
    assert result[3:5] == (25, 2.5)
    saved = db.read_database()[0]["detected"][key]
    assert saved["variant"] == "turbo" and saved["steps"] == 10 and saved["model_type"] == "Anima"
    assert "switch_step" not in saved and "sampler_name_2" not in saved
    assert Auto().settings(model)[3:6] == (10, 1.0, 6)


def test_concurrent_first_loads_leave_an_open_editor_valid():
    revision = db.fingerprint()
    names = [KEY, KEY.upper().replace("/", "\\"), "checkpoints/MOSS/new.safetensors"]
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(db.record_first_load, name, {"steps": 30}, "Oneko (2 Phasen)", "Test")
                   for name in names * 4]
        for future in futures:
            future.result()
    db.save_entry("models", KEY, {"cfg": 3.75}, revision)
    saved, _ = db.read_database()
    assert len(saved["detected"]) == 2
    assert saved["models"][KEY] == {"cfg": 3.75}
    with pytest.raises(db.DatabaseConflict):
        db.save_entry("models", KEY, {"cfg": 2.5}, revision)


def test_write_problems_do_not_abort_sampling_or_replace_bad_json(tmp_path, local_database, monkeypatch):
    model = loaded_model(tmp_path)
    store(cfg=2.5)
    before = local_database.read_bytes()
    with monkeypatch.context() as context:
        context.setattr(db.os, "replace", lambda *_: (_ for _ in ()).throw(PermissionError()))
        result = Auto().settings(model)
        assert result[4] == 2.5 and "Warnung" in json.loads(result[-1])
        assert local_database.read_bytes() == before
    local_database.write_text("{", encoding="utf-8")
    assert Auto().settings(model)[4] == 3.0
    assert local_database.read_bytes() == b"{"
    local_database.write_bytes(before)
    assert Auto().settings(model)[4] == 2.5
    assert KEY in db.read_database()[0]["detected"]


def test_optional_settings_are_appended_without_touching_original_widgets():
    required = ("unet_name", "clip_name", "vae_name", "weight_dtype", "clip_type", "clip_device")
    for cls, widgets, names in [
        (Diffusion, required, ("MODEL", "CLIP", "VAE", "modelname", "filename_modelname", "unet_name",
                               "clip_name", "vae_name", "folder")),
        (Checkpoint, ("ckpt_name",), ("MODEL", "CLIP", "VAE", "modelname", "ckpt_name", "folder")),
    ]:
        schema = cls.INPUT_TYPES()
        assert tuple(schema["required"]) == widgets
        assert schema["optional"]["sampler_mode"][1]["default"] == "Aus"
        assert schema["optional"]["model_type"][0] == "STRING"
        assert cls.RETURN_NAMES == names + Auto.RETURN_NAMES
        assert cls.RETURN_TYPES[len(names):] == Auto.RETURN_TYPES
        assert len(cls.OUTPUT_TOOLTIPS) == len(cls.RETURN_TYPES)
    assert Auto.INPUT_TYPES()["optional"]["model_type"][1]["default"] == ""


@pytest.mark.parametrize("cls,method,inputs,category,count", [
    (Diffusion, "load_models", {"unet_name": r"MOSS\new.safetensors", "clip_name": "x", "vae_name": "y"},
     "diffusion_models", 9),
    (Checkpoint, "load_checkpoint", {"ckpt_name": r"MOSS\new.safetensors"}, "checkpoints", 6),
])
def test_loader_off_legacy_and_enabled_equivalence(tmp_path, monkeypatch, cls, method, inputs, category, count):
    key = category + "/MOSS/new.safetensors"
    model = patcher(tmp_path, key=key)
    prefix = (model, object(), object(), *["name"] * (count - 3))
    loader = cls()
    calls = []

    def fake(**kwargs):
        calls.append(kwargs)
        return prefix

    monkeypatch.setattr(loader, method, fake)
    with monkeypatch.context() as context:
        context.setattr(db, "read_database", lambda: pytest.fail("disabled loader read the database"))
        raw = getattr(loader, cls.FUNCTION)(**inputs)
        assert cls.IS_CHANGED(**inputs) is False
    result = raw["result"]
    assert len(result) == len(cls.RETURN_TYPES)
    assert result[:count] == prefix
    assert all(isinstance(s, ExecutionBlocker) and s.message is None for s in result[count:-1])
    assert "inaktiv" in result[-1]
    stamp = cls.IS_CHANGED(sampler_mode="Automatisch")
    store(key, variant="turbo", steps=12, cfg=1.5, shift=4.75, switch_step=8)
    assert cls.IS_CHANGED(sampler_mode="Automatisch") != stamp
    assert cls.IS_CHANGED() is False
    raw = getattr(loader, cls.FUNCTION)(**inputs, sampler_mode="Automatisch")
    output, ui, _ = execution.get_output_from_returns([raw], loader)
    assert tuple(values[0] for values in output[:count]) == prefix
    expected = Auto().settings(model)
    assert tuple(values[0] for values in output[count:]) == expected
    assert expected[3:8] == (12, 1.5, 8, 4.75, True)
    assert db.read_database()[0]["detected"][key]["steps"] == 30
    assert json.loads(ui["oneko_sampling"][0])["Modellschlüssel"] == key
    assert calls == [inputs, inputs]
    single = getattr(loader, cls.FUNCTION)(**inputs, sampler_mode="Automatisch", sampler_profile="Core (1 Phase)")
    assert single["result"][count + 5] == 12


def test_model_keys_and_free_type_defaults(tmp_path, local_database):
    model = patcher(tmp_path, "FutureFlow")
    assert Auto().settings(model)[3:5] == (25, 4.0)
    assert not local_database.exists()
    store("FutureFlow", "model_types", steps=40, cfg=2.75, sampler_name="euler", scheduler="simple", shift=6)
    store(r"diffusion_models\MOSS\new.safetensors", cfg=3.25, switch_step=13)
    result = Auto().settings(model)
    assert result[3:7] == (40, 3.25, 13, 6)
    assert json.loads(result[-1])["Datenbank"] == ["Modelltyp", "Datei"]
    other = patcher(tmp_path, "futureflow", "diffusion_models/other/new.safetensors")
    assert Auto().settings(other)[3:7] == (40, 2.75, 24, 6)
    assert Auto().settings(patcher(tmp_path, "futureflow", "checkpoints/MOSS/new.safetensors"))[4] == 2.75
    store("Mein Modell 4.0", "model_types", steps=22)
    store(model_type="Mein Modell 4.0", cfg=0)
    assert Auto().settings(model)[3:5] == (22, 0)
    assert Auto().settings(model, model_type="MOSS")[3:5] == (30, 0)
    restored = json.loads(local_database.read_text(encoding="utf-8"))
    assert restored["models"][KEY]["model_type"] == "Mein Modell 4.0"
    assert all(":\\" not in key for key in restored["models"])


def test_custom_type_keeps_architecture_values_and_invalidation_is_per_file(tmp_path):
    inputs = {"sampler_mode": "Automatisch", "unet_name": r"MOSS\new.safetensors"}
    store("Meine Bilder", "model_types", cfg=2.75)
    stamp = Diffusion.IS_CHANGED(**inputs)
    store("diffusion_models/MOSS/other.safetensors", steps=32)
    assert Diffusion.IS_CHANGED(**inputs) == stamp
    store(model_type="Meine Bilder")
    assert Diffusion.IS_CHANGED(**inputs) != stamp
    assert Auto().settings(patcher(tmp_path))[3:7] == (30, 2.75, 18, 5)
    store(model_type="Meine Bilder", steps=1)
    result = Auto().settings(patcher(tmp_path))
    assert result[3:6] == (2, 2.75, 1) and "Warnung" in json.loads(result[-1])


@pytest.mark.parametrize("arch, display", [("moss_image", "MOSS"), ("krea2", "Krea 2")])
def test_architecture_and_display_name_share_one_type_entry(tmp_path, arch, display):
    store(arch, "model_types", steps=37)
    assert Auto().settings(patcher(tmp_path, arch))[3] == 37
    store(display, "model_types", steps=42)
    assert db.read_database()[0]["model_types"] == {display: {"steps": 42}}
    assert Auto().settings(patcher(tmp_path, arch), model_type=arch)[3] == 42


def test_integrated_example_connects_both_phases_at_the_new_slots():
    path = Path(__file__).parents[1] / "examples" / "oneko_cycler_sampling.json"
    graph = json.loads(path.read_text(encoding="utf-8"))
    nodes = {n["id"]: n for n in graph["nodes"]}
    assert [s["name"] for s in nodes[1]["outputs"]] == list(Diffusion.RETURN_NAMES)
    assert nodes[1]["widgets_values"][-3:] == ["Automatisch", "Oneko (2 Phasen)", ""]
    links = {(dst, nodes[dst]["inputs"][slot]["name"]): Diffusion.RETURN_NAMES[out]
             for _, src, out, dst, slot, _ in graph["links"] if src == 1}
    assert links[11, "end_at_step"] == links[12, "start_at_step"] == "switch_step"
    assert links[8, "steps"] == "steps" and links[7, "cfg"] == "cfg"
    assert links[15, "text"] == "info"


def test_explicit_workflow_variant_beats_database_and_db_beats_filename(tmp_path):
    name = "diffusion_models/MOSS/myTurbo.safetensors"
    model = patcher(tmp_path, key=name)
    assert Auto().settings(model)[7] is True
    store(name, variant="standard", steps=42)
    assert Auto().settings(model)[3:6] == (42, 3.0, 25)
    assert Auto().settings(model, rules="myTurbo.safetensors=turbo")[3:5] == (8, 1.0)
    assert Auto().settings(model, mode="Turbo", rules="myTurbo.safetensors=standard")[3:5] == (8, 1.0)
    db.save_entry("models", name, None, db.fingerprint())
    assert Auto().settings(model)[7] is True


def test_reload_edited_json_and_graceful_failure(tmp_path, local_database):
    node, model = Auto(), patcher(tmp_path)
    store(steps=40, sampler_name="not_installed", scheduler="missing")
    stamp = node.IS_CHANGED()
    result = node.settings(model)
    assert "not_installed" in json.loads(result[-1])["Fehlende Sampler"]
    assert result[2] == "simple"
    local_database.write_text(local_database.read_text(encoding="utf-8").replace("40", "38"), encoding="utf-8")
    assert node.IS_CHANGED() != stamp and node.settings(model)[3] == 38
    local_database.write_text("{", encoding="utf-8")
    result = node.settings(model)
    assert result[3:5] == (30, 3.0)
    assert "Warnung" in json.loads(result[-1])
    with pytest.raises(db.DatabaseError):
        store(steps=25)
    assert local_database.read_text(encoding="utf-8") == "{"


@pytest.mark.parametrize("invalid", [
    {"cfg": float("nan")}, {"shift": -1}, {"steps": 0}, {"steps": True}, {"cfg": 200},
    {"steps": 10, "switch_step": 10}, {"unused": 0}, {"variant": "invalid"}, {"model_type": " "},
])
def test_invalid_entry_does_not_destroy_existing_record(invalid, local_database):
    store(steps=20)
    before = local_database.read_bytes()
    with pytest.raises(db.DatabaseError):
        store(**invalid)
    assert local_database.read_bytes() == before


def test_conflicting_editor_and_failed_write_protect_current_values(local_database, monkeypatch):
    first = store(steps=11)
    store(steps=15)
    with pytest.raises(db.DatabaseConflict):
        db.save_entry("models", KEY, {"steps": 16}, first)
    with pytest.raises(db.DatabaseError):
        store("../outside", steps=25)
    with monkeypatch.context() as context:
        context.setattr(db.os, "replace", lambda *_: (_ for _ in ()).throw(PermissionError()))
        with pytest.raises(PermissionError):
            store(steps=35)
    assert db.read_database()[0]["models"][KEY]["steps"] == 15
    assert not list(local_database.parent.glob("*.tmp"))


def test_local_editor_round_trip(monkeypatch, local_database):
    monkeypatch.setattr(db.folder_paths, "get_filename_list", lambda folder: [r"MOSS\new.safetensors"])

    async def run():
        app = web.Application()
        url = "/oneko/model-database"
        app.router.add_get(url, routes.model_database_request)
        app.router.add_post(url, routes.model_database_request)
        async with TestClient(TestServer(app)) as client:
            response = await client.get(url)
            data = await response.json()
            assert KEY in data["files"] and "simple" in data["schedulers"]
            assert not local_database.exists()
            db.record_first_load(KEY, {"steps": 30}, "Oneko (2 Phasen)", "Test")
            refreshed = await (await client.get(url)).json()
            assert refreshed["detected"][KEY]["steps"] == 30 and refreshed["revision"] == data["revision"]
            body = {"section": "models", "name": KEY, "fields": {"cfg": 7}, "revision": data["revision"]}
            assert (await client.post(url, json=body, headers={"Sec-Fetch-Site": "cross-site"})).status == 400
            response = await client.post(url, json=body)
            assert response.status == 200 and local_database.exists()
            assert (await client.post(url, json=body)).status == 409
            assert (await (await client.get(url)).json())["models"][KEY]["cfg"] == 7
            body.update(revision=(await response.json())["revision"], fields=None)
            assert (await client.post(url, json=body)).status == 200
            assert not db.read_database()[0]["models"]
            monkeypatch.setattr(routes, "_is_local_request", lambda _: False)
            assert (await client.get(url)).status == 403
            assert (await client.post(url, json=body)).status == 403

    asyncio.run(run())
