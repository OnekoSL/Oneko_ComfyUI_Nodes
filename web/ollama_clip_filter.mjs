const prefixes = { anima: "[Anima] ", moss_image: "[MOSS] ", krea2: "[Krea 2] " };
const installed = new WeakSet();

export function installOllamaClipFilter(node) {
    if (node?.comfyClass !== "OnekoOllamaCLIPLoader" && node?.type !== "OnekoOllamaCLIPLoader") return;
    const profile = node.widgets?.find(w => w.name === "profile");
    const model = node.widgets?.find(w => w.name === "model");
    if (!profile || !Array.isArray(model?.options?.values) || installed.has(model)) return;
    installed.add(model);

    let all = model.options.values;
    function choices(value) {
        const prefix = prefixes[value];
        return prefix ? all.filter(name => name.startsWith(prefix)) : all;
    }

    // Keep Core's full refresh list, including models belonging to other profiles.
    Object.defineProperty(model.options, "values", {
        configurable: true, enumerable: true,
        get() { return choices(profile.value); },
        set(values) { all = values; },
    });
    const callback = profile.callback;
    profile.callback = function (value, ...args) {
        const result = callback?.call(this, value, ...args);
        const matches = choices(value);
        if (!matches.includes(model.value)) {
            model.value = matches[0] ?? "Kein passendes Modell installiert";
            model.callback?.(model.value);
            node.graph?.setDirtyCanvas?.(true, true);
        }
        return result;
    };
}
