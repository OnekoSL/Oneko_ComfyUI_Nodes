const targets = new Set(["OnekoDiffusionClipVaeCyclerLoader", "OnekoCheckpointCyclerLoader", "OnekoAutoSamplerSettings"]);
const buttons = new WeakMap();
const numbers = new Set(["steps", "cfg", "shift", "switch_step"]);
const endpoint = "/oneko/model-database";

export function selectedModel(node) {
    const loaderName = (n) => {
        for (const [widget, folder] of [["unet_name", "diffusion_models"], ["ckpt_name", "checkpoints"]]) {
            if (n?.inputs?.some((i) => i.name === widget && i.link != null)) continue;
            const name = n?.widgets?.find((w) => w.name === widget)?.value;
            if (typeof name === "string" && name) return folder + "/" + name.replaceAll("\\", "/");
        }
        return "";
    };
    const own = loaderName(node);
    if (own) return own;
    for (const name of ["model", "model_name"]) {
        const index = node.inputs?.findIndex((i) => i.name === name);
        if (index >= 0) {
            const linked = loaderName(node.getInputNode?.(index));
            if (linked) return linked;
        }
    }
    return "";
}

export function installDatabaseButton(node, open) {
    if (!targets.has(node?.comfyClass ?? node?.type)) return;
    if (!buttons.has(node)) {
        let last = null;
        const button = node.addWidget("button", "Modelldatenbank öffnen …", null, () => open(last), { serialize: false });
        button.serialize = false;
        buttons.set(node, button);
        const original = node.onExecuted;
        node.onExecuted = function (message) {
            const result = original?.apply(this, arguments);
            if (message?.oneko_sampling?.length) {
                try { last = JSON.parse(message.oneko_sampling.at(-1)); }
                catch { last = null; }
                button.label = last?.Variante ? "Modelldatenbank · " + last.Modell + " · " + last.Variante
                    : "Modelldatenbank öffnen …";
                node.graph?.setDirtyCanvas?.(true, false);
            }
            return result;
        };
    }
    const size = node.computeSize?.();
    if (node.size && size?.[1] > node.size[1]) node.setSize?.([node.size[0], size[1]]);
}

export function entryFields(fields, section, initial = {}) {
    const result = {};
    for (const [key, raw] of fields) {
        const value = raw.trim();
        if (!value || (section === "model_types" && key === "model_type")) continue;
        const parsed = numbers.has(key) ? Number(value) : value;
        // Only values supplied by the editor's automatic prefill are excluded.
        // An existing manual setting stays explicit even if the first value matches.
        if (initial[key] !== parsed) result[key] = parsed;
    }
    return result;
}

async function request(api, body) {
    const options = body ? {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
    } : { cache: "no-store" };
    const response = await api.fetchApi(endpoint, options);
    if (response.status === 404) throw new Error("Bitte ComfyUI neu starten und den Browser-Tab neu laden.");
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Die Modelldatenbank ist nicht erreichbar.");
    return data;
}

const template = '<style>' + [
    '.oneko-db{width:min(650px,92vw);max-height:90vh;overflow:auto;box-sizing:border-box;padding:22px;border:1px solid #737880;border-radius:12px;background:var(--comfy-menu-bg,#252525);color:var(--input-text,#eee);font:14px/1.45 system-ui,sans-serif;box-shadow:0 12px 64px #0008}',
    '.oneko-db::backdrop{background:#0009}',
    '.oneko-db h2{margin:0;font:600 20px system-ui}',
    '.oneko-db p{margin:7px 0 15px;overflow-wrap:anywhere}',
    '.oneko-db .grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(224px,100%),1fr));gap:12px}',
    '.oneko-db label{display:block;min-width:0;font-weight:500}',
    '.oneko-db label[data-origin]::before{content:attr(data-origin);float:right;font-size:12px;font-weight:400;opacity:.8}',
    '.oneko-db label[data-origin="Erstwert"] :is(select,input){border-left:3px solid #49997c}',
    '.oneko-db :is(select,input,button){border:1px solid #7778;border-radius:6px;color:inherit;background:var(--comfy-input-bg,#393939);padding:8px;font:inherit;box-sizing:border-box}',
    '.oneko-db :is(select,input){display:block;width:100%;margin-top:4px}',
    '.oneko-db button{cursor:pointer;padding:7px 14px}',
    '.oneko-db button:hover{border-color:currentColor}',
    '.oneko-db button:disabled{opacity:.5;cursor:default}',
    '.oneko-db footer{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin-top:18px}',
    '.oneko-db [type=submit]{background:#19644e;color:#fff}',
    '.oneko-db [data-delete]{margin-right:auto}',
    '.oneko-db [role=alert]{color:#e98061;margin:12px 0 0}',
    '.oneko-db [hidden]{display:none!important}',
    '.oneko-db .source{margin-bottom:14px;padding-bottom:14px;border-bottom:1px solid #8886}',
    '.oneko-db .last{border-left:3px solid #49997c;padding-left:10px;font-size:13px}',
].join("") + '</style>' + [
    '<h2>Oneko · Modelldatenbank</h2>',
    '<p>Erstwerte stammen aus der automatischen Erkennung. Nur bearbeitete Felder werden als manuelle Vorgaben gespeichert.</p>',
    '<p class="last" hidden></p><p data-loading>Modellliste wird geladen …</p>',
    '<form hidden><div class="grid source">',
    '<label>Gültig für<select data-section><option value="models">Eine Modelldatei</option><option value="model_types">Einen Modelltyp</option></select></label>',
    '<button type="button" data-last hidden>Zuletzt berechnete Datei wählen</button>',
    '<label style="grid-column:1/-1">Modelldatei<select data-file></select></label>',
    '<div style="grid-column:1/-1;overflow-wrap:anywhere" data-detection hidden></div>',
    '<label>Modelltyp<input name="model_type" list="oneko-types" placeholder="Automatisch oder freie Eingabe" maxlength="128" autocomplete="off"></label>',
    '<datalist id="oneko-types"></datalist>',
    '<label>Variante<select name="variant"><option value="">Automatisch</option><option value="standard">Standard</option><option value="turbo">Turbo</option></select></label>',
    '</div><div class="grid">',
    '<label>Steps gesamt<input name="steps" type="number" min="1" max="10000" placeholder="Automatisch"></label>',
    '<label>CFG<input name="cfg" type="number" min="0" max="100" step="any" placeholder="Automatisch"></label>',
    '<label>Sampler 1<select name="sampler_name"></select></label>',
    '<label>Sampler 2<select name="sampler_name_2"></select></label>',
    '<label>Scheduler<select name="scheduler"></select></label>',
    '<label>Wechsel nach Schritt<input name="switch_step" type="number" min="1" max="9999" placeholder="60 % der Steps"></label>',
    '<label>AuraFlow-Shift<input name="shift" type="number" min="0.01" max="100" step="any" placeholder="Automatisch"></label>',
    '</div><p data-hint></p><footer><button type="button" data-delete>Vorgabe löschen</button>',
    '<button type="button" data-close>Abbrechen</button><button type="submit">Speichern</button></footer></form>',
    '<p role="alert"></p><button type="button" data-dismiss>Schließen</button>',
].join("");

export async function openModelDatabase(api, node, last) {
    if (document.querySelector("dialog.oneko-db")) return;
    const dialog = document.createElement("dialog");
    dialog.className = "oneko-db";
    dialog.innerHTML = template; // Static markup only. All model names use DOM text/value setters.
    const get = (selector) => dialog.querySelector(selector);
    const form = get("form"), section = get("[data-section]"), file = get("[data-file]");
    const type = form.elements.model_type, remove = get("[data-delete]"), error = get("[role=alert]");
    const previous = get("[data-last]"), lastKey = last?.["Modellschlüssel"];
    const selected = selectedModel(node);
    dialog.addEventListener("close", () => dialog.remove(), { once: true });
    get("[data-close]").onclick = get("[data-dismiss]").onclick = () => dialog.close();
    document.body.append(dialog);
    dialog.showModal();
    if (last?.Variante) {
        get(".last").hidden = false;
        get(".last").textContent = ["Letzter Lauf", last.Datei, last.Modell, last.Variante,
            last.Steps + " Steps", "CFG " + last.CFG, last.Erkennung, last.Warnung].filter(Boolean).join(" · ");
    }
    let data;
    try { data = await request(api); }
    catch (e) { error.textContent = e.message; return; }
    finally { get("[data-loading]").hidden = true; }
    if (!dialog.open) return;
    get("[data-dismiss]").hidden = true;
    form.hidden = false;
    const detected = data.detected ?? {};
    const files = new Set([selected, lastKey, ...Object.keys(data.models), ...Object.keys(detected), ...data.files].filter(Boolean));
    if (!selected && !lastKey) file.add(new Option("Datei auswählen …", ""));
    for (const key of files) file.add(new Option(key, key));
    const types = new Set([...Object.values(data.type_labels), last?.Modell, ...Object.keys(data.model_types),
        ...Object.values(data.models).map((o) => o?.model_type), ...Object.values(detected).map((o) => o?.model_type)]);
    for (const label of types) if (label) get("datalist").append(new Option(label, label));
    for (const name of ["sampler_name", "sampler_name_2", "scheduler"]) {
        const menu = form.elements[name];
        menu.add(new Option("Automatisch", ""));
        for (const value of name === "scheduler" ? data.schedulers : data.samplers) menu.add(new Option(value, value));
    }
    const isFile = () => section.value === "models";
    const key = () => isFile() ? file.value : type.value.trim();
    const match = (s) => {
        const label = s.toLowerCase();
        if (isFile()) return label.replaceAll("\\", "/");
        return Object.hasOwn(data.type_labels, label) ? data.type_labels[label].toLowerCase() : label;
    };
    let initial = {};
    function populate() {
        initial = {};
        error.textContent = "";
        file.parentElement.hidden = !isFile();
        file.required = isFile();
        type.required = !isFile();
        previous.hidden = !isFile() || !lastKey || lastKey === file.value;
        const entries = data[section.value];
        const stored = Object.keys(entries).find((s) => match(s) === match(key()));
        const fields = stored ? entries[stored] : {};
        const recorded = isFile() && Object.keys(detected).find((s) => match(s) === match(key()));
        const first = recorded ? detected[recorded] : null;
        const detection = get("[data-detection]");
        detection.hidden = !first;
        detection.textContent = first ? ["Ersterkennung", first.profile, first.reason].filter(Boolean).join(" · ") : "";
        for (const el of form.elements) {
            if (!el.name) continue;
            delete el.parentElement.dataset.origin;
            if (!isFile() && el === type) continue;
            const manual = fields?.[el.name];
            const value = manual ?? first?.[el.name] ?? "";
            if (manual != null && manual !== "auto") {
                el.parentElement.dataset.origin = "Manuell";
            } else if (manual == null && value !== "") {
                initial[el.name] = value;
                el.parentElement.dataset.origin = "Erstwert";
            }
            if (el.tagName === "SELECT" && value && ![...el.options].some((o) => o.value === value)) {
                el.add(new Option(value + " (fehlt)", value));
            }
            el.value = value === "auto" && el.name === "variant" ? "" : value;
        }
        remove.disabled = !stored;
        get("[data-hint]").textContent = (isFile() ? "Es gelten zuerst manuelle Dateiwerte, dann Typvorgaben und das aktuelle Profil. Die Erstwerte dienen zum Vergleich."
                : "Den Typ frei eingeben oder auswählen. Er gilt für alle zugeordneten Dateien.");
    }
    form.addEventListener("input", ({ target }) => {
        if (!target.name || (!isFile() && target === type)) return;
        delete initial[target.name];
        if (target.value.trim()) target.parentElement.dataset.origin = "Manuell";
        else delete target.parentElement.dataset.origin;
    });
    section.onchange = () => {
        if (!isFile() && !type.value && lastKey === file.value) type.value = last?.Modell ?? "";
        populate();
    };
    file.onchange = populate;
    type.oninput = () => { if (!isFile()) populate(); };
    previous.onclick = () => { file.value = lastKey; populate(); };
    async function save(fields) {
        error.textContent = "";
        const submit = get("[type=submit]");
        if (submit.disabled) return;
        submit.disabled = true;
        try {
            await request(api, { section: section.value, name: key(), fields, revision: data.revision });
            dialog.close();
        } catch (e) { error.textContent = e.message; }
        finally { submit.disabled = false; }
    }
    remove.onclick = () => { if (window.confirm("Manuelle Vorgabe für alle Workflows löschen? Die Ersterkennung bleibt erhalten.\n" + key())) save(null); };
    form.onsubmit = (event) => {
        event.preventDefault();
        const fields = entryFields(new FormData(form), section.value, initial);
        if (Object.keys(fields).length) save(fields);
        else if (!remove.disabled) remove.click();
        else dialog.close();
    };
    populate();
}
