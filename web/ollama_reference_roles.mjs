import { settingHelp } from "./ollama_reference_help.mjs?v=3";

const oldPeople = new Map([
    ["Person links", "Links"], ["Person mittig", "Mitte"], ["Person rechts", "Rechts"],
]);

// Keep these explanations out of the serialized role values and the prompt sent to Ollama.
const roleHelp = new Map([
    ["Motiv", [
        "Form, Aussehen, Material und markante Details des Hauptmotivs.",
        "Wähle diese Rolle, wenn du zum Beispiel ein bestimmtes Motorrad in einer neuen Umgebung zeigen möchtest.",
    ]],
    ["Hintergrund", [
        "Umgebung, Tageszeit und markante Details des Ortes bis an den Bildrand.",
        "Auch leuchtende Pilze am vorderen Wegrand gehören zum Wald. Personen aus der Vorlage bleiben außen vor.",
    ]],
    ["Style", [
        "Bildmedium und Zeichentechnik sind voreingestellt. Ornamentik und Formensprache kannst du getrennt zuschalten. Sind alle vier Schalter aus, bleibt der Stilname.",
        "Wähle Automatisch für das ganze Bild oder eine feste Position für einen Bereich. Die Handlung kommt aus der Szene. Für vorgegebene Frisuren lass die Formensprache aus.",
    ]],
    ["Szene", [
        "Schauplatz, Handlung und räumliche Beziehungen zwischen den Beteiligten.",
        "Stelle die Situation mit eigenen Figuren nach. Zum Beispiel reicht eine Figur der anderen am Bahnsteig einen Schirm.",
    ]],
    ["Person", [
        "Die Figur aus deinem Text erhält passende Gesichtszüge und Haare aus dem Porträt. Deine ausdrücklichen Angaben haben Vorrang.",
        "Wähle für Kleidung, Pose und Gesichtsausdruck derselben Figur dieselbe Position.",
    ]],
    ["Farbpalette", [
        "Hauptfarben, Akzentfarben, Farbtöne und ihre ungefähren Anteile.",
        "Übernimm etwa das tiefe Blau und die goldenen Akzente der Vorlage. Die Beleuchtung kannst du separat festlegen.",
    ]],
    ["Licht", [
        "Lichtrichtung, Härte, Farbtemperatur, Glanzlichter und Schatten.",
        "Übertrage zum Beispiel weiches Gegenlicht bei Sonnenuntergang auf ein neues Motiv.",
    ]],
    ["Gesicht", [
        "Gesichtszüge und Haare der Hauptperson.",
        "Gib einer bereits vorgesehenen Figur diese Merkmale, ohne eine weitere Person hinzuzufügen.",
    ]],
    ["Gesichtsausdruck", [
        "Ausdruck und Stärke des Hauptgesichts, auch besondere Augenformen, Schmollbacken und Comic-Symbole. „Mimik absichern“ prüft beide Augen, Brauen, Lippen, Zähne und Mundwinkel einzeln.",
        "Wähle pro Figur eine Mimikvorlage und dieselbe Position wie bei „Person“. Ein ausdrücklich gewünschter Ausdruck im Szenentext geht vor.",
    ]],
    ["Pose", [
        "Körperhaltung, Blickrichtung, Gesten sowie die Stellung von Armen und Beinen.",
        "Bei einem Gruppenfoto wählst du Automatisch und gibst den Porträts verschiedene feste Positionen. Eine einzelne Pose mit fester Position hat dort Vorrang.",
    ]],
    ["Kleidung", [
        "Sichtbare Kleidungsstücke, Accessoires, Stoffe und Farben.",
        "Gib deiner Figur das Outfit der Vorlage. Wähle dafür dieselbe feste Position wie bei „Person“.",
    ]],
    ["Kameraperspektive", [
        "Blickwinkel, Kamerahöhe, Aufnahmeabstand, Objektivwirkung und Schärfentiefe.",
        "Zeige dein Motiv aus demselben Blickwinkel, etwa als Nahaufnahme von unten.",
    ]],
    ["Bildaufbau", [
        "Bildausschnitt, Anordnung, freie Flächen und die Verteilung von Vorder- und Hintergrund.",
        "Übernimm die Komposition für andere Motive, etwa die Hauptfigur links und viel freien Platz rechts.",
    ]],
]);

const refreshHelp = new WeakMap();
const outputWarnings = new WeakMap();
const executionWarnings = new WeakMap();

function refreshOutputWarning(node) {
    const external = node.inputs?.some(input => input.name === "output_mode" && input.link != null);
    const mode = external ? null : node.widgets.find(w => w.name === "output_mode")?.value;
    const prompt = node.outputs?.[0]?.links?.length;
    const notes = node.outputs?.slice(1).filter(slot => slot.links?.length) ?? [];
    let text = "";
    if (mode === "Präprompt" && prompt) {
        text = "⚠ prompt inaktiv → " + (notes.length ? "Beides" : "Prompt") + " wählen";
    } else if (mode === "Prompt" && notes.length) {
        const label = notes.length === 1 ? notes[0].name : "Präprompt-Ausgänge";
        text = "⚠ " + label + " inaktiv → " + (prompt ? "Beides" : "Präprompt") + " wählen";
    }
    setWarning(node, outputWarnings, text);
}

function setWarning(node, warnings, text) {
    if (!node.badges || !globalThis.LGraphBadge) return;
    const old = warnings.get(node);
    if ((old?.text ?? "") === text) return;
    const index = node.badges.indexOf(old);
    if (index >= 0) node.badges.splice(index, 1);
    warnings.delete(node);
    if (text) {
        const badge = new globalThis.LGraphBadge({ text, bgColor: "#873900", fgColor: "#fff4d6" });
        warnings.set(node, badge);
        node.badges.push(badge);
    }
    node.setDirtyCanvas?.(true, true);
}
const canvasMenus = new WeakMap();
const relatedHelp = new Map([
    ["temperature", ["top_p", "top_k"]],
    ["top_k", ["temperature", "top_p"]],
    ["target_profile", ["detail_level"]],
    ["output_mode", ["detail_level", "fill_mode"]],
]);

function helpFor(node, name, value) {
    if (/^references\.role_\d+$/.test(name)) {
        const role = roleHelp.get(value);
        return role && [value, ...role];
    }
    const key = /^references\.position_\d+$/.test(name) ? "position" : name;
    if (key === "position" && (value === "Region 1" || value === "Region 2")) {
        return [value, value === "Region 1" ? "Links oder oben, je nach Aufteilung." : "Rechts oder unten, je nach Aufteilung.",
            "Die Zuordnung wechselt mit der Aufteilung. Wähle dieselbe Region für zusammengehörige Referenzen."];
    }
    return settingHelp(key, value, field => node?.widgets.find(w => w.name === field)?.value);
}

function installHelp(node, widget) {
    const existing = refreshHelp.get(widget);
    if (existing) return existing();
    const { name, tooltip: fallback } = widget;
    if (!/^references\.(role|position)_\d+$/.test(name) && !helpFor(node, name, widget.value)) return;
    const refresh = () => {
        const text = helpFor(node, name, widget.value)?.join("\n\n") ?? fallback;
        if (widget.tooltip === text) return;
        widget.tooltip = text;
        // Vue Nodes caches the tooltip when the widget is registered.
        if (widget.widgetId != null) widget.setNodeId?.(node.id);
    };
    refreshHelp.set(widget, refresh);
    refresh();
    if (name === "instruction" && widget.element) widget.element.title = widget.tooltip;
    if (["instruction", "seed", "ollama_url"].includes(name)) return;

    // Canvas menus lack a widget ID. Remember only menus opened by this node's own combos.
    if (widget.type === "combo" && widget.onClick) {
        const onClick = widget.onClick;
        widget.onClick = function (...args) {
            const doc = args[0]?.e?.target?.ownerDocument ?? document;
            const before = new Set(doc.querySelectorAll(".litecontextmenu"));
            const result = onClick.apply(this, args);
            for (const menu of doc.querySelectorAll(".litecontextmenu")) {
                if (!before.has(menu)) canvasMenus.set(menu, { node, name });
            }
            return result;
        };
    }
    if (name === "ollama_model" || name === "references") return;
    const callback = widget.callback;
    widget.callback = function (...args) {
        const result = callback?.apply(this, args);
        refresh();
        if (name === "output_mode") refreshOutputWarning(node);
        const affected = relatedHelp.get(name);
        if (affected) {
            for (const other of node.widgets) {
                if (affected.includes(other.name)) refreshHelp.get(other)?.();
            }
        }
        return result;
    };
}

function menuOwner(menu, graph) {
    if (menu.matches(".litecontextmenu")) return canvasMenus.get(menu);
    if (!menu.id) return;
    const button = menu.ownerDocument.querySelector(
        `:is([data-node-type="OnekoOllamaReferencePrompt"],[data-node-type="OnekoOllamaRegionalConditioning"]) ` +
        `[role=combobox][aria-controls="${CSS.escape(menu.id)}"]`
    );
    if (!button) return;
    const id = button.closest("[data-node-id]")?.dataset.nodeId;
    const name = button.closest("[data-widget-name]")?.dataset.widgetName;
    return { node: graph?.getNodeById(id), name };
}

// Canvas and Vue use different menus. Neither exposes per-option tooltips.
export function showReferenceHelp(event, enabled, graph) {
    const item = event.target.closest?.(".litemenu-entry, [role=option]");
    if (!item || item.contains(event.relatedTarget)) return;
    const menu = item.closest(".litecontextmenu, [role=listbox]");
    if (!menu) return;
    const owner = menuOwner(menu, graph);
    if (!owner || !enabled()) return;
    const value = item.dataset.value ?? item.getAttribute("aria-label");
    const help = helpFor(owner.node, owner.name, value);
    if (!help) return;

    const doc = menu.ownerDocument;
    const tip = doc.createElement("div");
    if (!tip.showPopover) {
        item.title = help.join("\n\n");
        return;
    }
    // Keep the tip in the menu's lifetime, but outside its clipping and zoom.
    tip.popover = "manual";
    tip.setAttribute("role", "tooltip");
    tip.style.cssText = `
        position: fixed; inset: auto; margin: 0; pointer-events: none; box-sizing: border-box;
        width: min(330px, 94vw); padding: 12px 14px; white-space: normal; text-align: left;
        font: 14px/1.45 system-ui, sans-serif; color: var(--foreground, #eee);
        background: var(--comfy-menu-bg, #252525); border: 1px solid var(--border-color, #666);
        border-radius: 8px; box-shadow: 0 4px 16px #0005;`;
    const heading = doc.createElement("strong");
    heading.textContent = help[0];
    heading.style.cssText = "display: block; margin-bottom: 4px";
    const usage = doc.createElement("div");
    usage.textContent = help[2];
    usage.style.marginTop = "8px";
    tip.append(heading, help[1], usage);
    menu.append(tip);
    tip.showPopover();
    const box = menu.getBoundingClientRect();
    const row = item.getBoundingClientRect();
    const { width, height } = tip.getBoundingClientRect();
    const right = box.right + 10;
    let x = right + width <= innerWidth ? right : box.left - width - 10;
    let y = row.top + (row.height - height) / 2;
    if (x < 0) {
        // On small screens keep the hovered row visible.
        x = (innerWidth - width) / 2;
        y = row.top > height + 10 ? row.top - height - 8 : row.bottom + 8;
    }
    tip.style.left = Math.max(6, x) + "px";
    tip.style.top = Math.max(6, Math.min(y, innerHeight - height - 6)) + "px";
    item.addEventListener("pointerleave", () => tip.remove(), { once: true });
}

// Older graphs stored one widget per image between the count and the seed.
// Expand them before LiteGraph can mistake the next role or seed for a position.
export function migrateReferenceInputs(data, outputs) {
    const values = data.widgets_values;
    const named = data.widgets_values_named;
    const count = Number.parseInt(named?.references ?? values?.[3], 10);
    if (!Number.isInteger(count) || count < 0 || count > 16) return data;
    const oldOutputs = data.outputs?.length === 1;
    const oldValues = count > 0 && Array.isArray(values) && typeof values[4 + count] === "number";
    if (!oldOutputs && !oldValues && (!named || "output_mode" in named)) return data;
    const updated = { ...data };
    if (oldOutputs) {
        updated.outputs = [data.outputs[0], ...outputs.slice(1).map(({ name, type }) => ({ name, type, links: null }))];
        if (data.size) updated.size = [data.size[0], data.size[1] + 20 * (7 - Math.min(count, 7)) + 24 * (count + 2)];
    }
    if (named) updated.widgets_values_named = { ...named };
    const pairs = [];
    for (let n = 1; n <= count; n++) {
        const roleKey = `references.role_${n}`;
        const positionKey = `references.position_${n}`;
        const role = named?.[roleKey] ?? values?.[3 + n];
        const position = named?.[positionKey] ?? oldPeople.get(role) ?? "Automatisch";
        const current = oldPeople.has(role) ? "Person" : role;
        pairs.push(current, position);
        if (named) {
            updated.widgets_values_named[roleKey] = current;
            updated.widgets_values_named[positionKey] = position;
        }
    }
    if (oldValues) {
        updated.widgets_values = [...values.slice(0, 4), ...pairs, ...values.slice(4 + count)];
    }
    return updated;
}

// DynamicCombo may use the internal field names even when the schema supplies a display name.
function labelSculpt(node) {
    const selector = node.widgets.find(widget => widget.name === "sculpt");
    if (!selector) return;
    selector.label = "CLIP Sculpt";
    const spec = node.comfyDynamic?.dynamicCombo?.sculpt?.inputSpec?.[1];
    const fields = spec?.options?.find(option => option.key === selector.value)?.inputs?.optional;
    if (!fields) return;
    for (const widget of node.widgets) {
        if (!widget.name?.startsWith("sculpt.")) continue;
        const label = fields[widget.name.slice(7)]?.[1]?.display_name;
        if (label) widget.label = label;
    }
}

function labelReferences(node, restoreRoles = false) {
    labelSculpt(node);
    for (const input of node.inputs ?? []) {
        const image = /^references\.image_(\d+)$/.exec(input.name);
        if (image) input.label = `Bild ${image[1]}`;
    }
    for (const widget of node.widgets) {
        const position = /^references\.position_(\d+)$/.exec(widget.name);
        if (position) widget.label = `Position für Bild ${position[1]}`;
        const role = /^references\.role_(\d+)$/.exec(widget.name);
        if (role) widget.label = `Rolle für Bild ${role[1]}`;
        installHelp(node, widget);
        if (!role) continue;
        // While the graph is loading, a rebuilt widget can still hold another field's value.
        // Only add a legacy choice after the saved values have been restored.
        const choices = widget.options?.values;
        if (restoreRoles && Array.isArray(choices) && typeof widget.value === "string" &&
            widget.value.trim() && !choices.includes(widget.value)) {
            widget.options.values = [widget.value, ...choices];
        }
    }
}

export function preserveReferenceRoles(node, configuringGraph) {
    const count = node.widgets?.find(widget => widget.name === "references");
    if (!count) return;
    const sculpt = node.widgets.find(widget => widget.name === "sculpt");
    if (sculpt) {
        const onChange = sculpt.callback;
        sculpt.callback = function (...args) {
            const result = onChange?.apply(this, args);
            labelSculpt(node);
            return result;
        };
    }
    // Leave room for the scene and the long Ollama tag on newly added nodes.
    if (!configuringGraph() && node.size && node.setSize) {
        const base = node.widgets.some(widget => widget.name === "orientation") ? 1004 : 690;
        const height = base + 24 * node.widgets.filter(widget => widget.name?.startsWith("style_") ||
            widget.name === "sculpt" || widget.name?.startsWith("sculpt.")).length;
        node.setSize([Math.max(node.size[0], 640), Math.max(node.size[1], height)]);
    }
    labelReferences(node);
    const connectionsChanged = node.onConnectionsChange;
    node.onConnectionsChange = function (...args) {
        const result = connectionsChanged?.apply(this, args);
        // LiteGraph can still be updating the link arrays during the callback.
        queueMicrotask(() => refreshOutputWarning(this));
        return result;
    };
    refreshOutputWarning(node);
    const executed = node.onExecuted;
    node.onExecuted = function (message, ...args) {
        const result = executed?.call(this, message, ...args);
        const text = [...new Set(message?.reference_warnings)].join(" · ");
        setWarning(this, executionWarnings, text ? "⚠ " + text : "");
        return result;
    };
    const configure = node.configure;
    if (configure && node.outputs?.length === 7) {
        node.configure = function (data, ...args) {
            return configure.call(this, migrateReferenceInputs(data, this.outputs), ...args);
        };
    }
    const onConfigure = node.onConfigure;
    node.onConfigure = function (...args) {
        const result = onConfigure?.apply(this, args);
        setWarning(this, executionWarnings, "");
        labelReferences(this, true);
        queueMicrotask(() => refreshOutputWarning(this));
        return result;
    };
    const value = Object.getOwnPropertyDescriptor(count, "value");
    if (!value?.set || !value.configurable) return;

    // DynamicCombo rebuilds its widgets on resize. Keep the roles of the surviving sockets.
    Object.defineProperty(count, "value", {
        ...value,
        set(next) {
            if (configuringGraph() || next === value.get.call(this)) {
                value.set.call(this, next);
                labelReferences(node);
                return;
            }
            // Keep the existing writing space when adding or removing pairs of dropdowns.
            const extraHeight = node.computeSize && node.size && node.size[1] - node.computeSize()[1];
            const settings = new Map(node.widgets
                .filter(widget => /^references\.(role|position)_\d+$/.test(widget.name) ||
                    widget.name?.startsWith("style_") || widget.name === "target_profile" ||
                    widget.name === "sculpt" || widget.name?.startsWith("sculpt."))
                .map(widget => [widget.name, widget.value]));
            value.set.call(this, next);
            const mode = node.widgets.find(widget => widget.name === "sculpt");
            if (mode && settings.has("sculpt") && mode.value !== settings.get("sculpt")) {
                mode.value = settings.get("sculpt");
            }
            settings.delete("sculpt");
            for (const widget of node.widgets) {
                if (settings.has(widget.name) && widget.value !== settings.get(widget.name)) {
                    widget.value = settings.get(widget.name);
                }
            }
            labelReferences(node, true);
            if (Number.isFinite(extraHeight) && node.setSize) {
                node.setSize([node.size[0], node.computeSize()[1] + Math.max(0, extraHeight)]);
            }
        },
    });
}
