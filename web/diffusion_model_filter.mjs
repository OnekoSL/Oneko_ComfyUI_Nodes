const installed = new WeakMap();

export function installDiffusionModelFilter(node) {
    if (node?.comfyClass !== "OnekoDiffusionClipVaeCyclerLoader"
        && node?.type !== "OnekoDiffusionClipVaeCyclerLoader") return null;
    const model = node.widgets?.find((widget) => widget.name === "unet_name");
    if (!model) return null;
    if (installed.has(model)) return installed.get(model);
    const control = model.linkedWidgets?.find((widget) => widget.name === "control_after_generate");
    const filter = model.linkedWidgets?.find((widget) => widget.name === "control_filter_list");
    if (!control || !filter) return null;

    let allValues = model.options.values;
    function activeFilter() {
        if (control.value === "fixed" || node.inputs?.some((input) =>
            (input.widget?.name === model.name || input.name === model.name) && input.link != null
        )) return "";
        return typeof filter.value === "string" ? filter.value : "";
    }
    function matchingValues() {
        const query = activeFilter();
        if (!query) return allValues;
        if (query.startsWith("/") && query.endsWith("/")) {
            let regex;
            try { regex = new RegExp(query.slice(1, -1)); }
            catch { throw new Error("Modellwechsel: Der reguläre Ausdruck im Modellfilter ist ungültig."); }
            return allValues.filter((value) => regex.test(value));
        }
        return allValues.filter((value) => value.toLocaleLowerCase().includes(query.toLocaleLowerCase()));
    }

    // Keep the full inventory when Core refreshes it. Both native cycling and
    // combo fallbacks must see the same filtered list, including after reload.
    Object.defineProperty(model.options, "values", {
        configurable: true,
        enumerable: true,
        get() {
            try { return matchingValues(); }
            catch { return []; } // Report invalid filters when queueing, not while drawing.
        },
        set(values) { allValues = values; },
    });

    function ensureSelection(strict = true) {
        if (!activeFilter()) return;
        let matches;
        try { matches = matchingValues(); }
        catch (error) {
            if (strict) throw error;
            return;
        }
        if (!matches.length) {
            if (strict) throw new Error(`Modellwechsel: Kein verfügbares Modell passt zum Filter „${filter.value}“. Bitte Filter oder Modellliste prüfen.`);
            return;
        }
        if (matches.includes(model.value)) return;
        model.value = matches[0];
        model.callback?.(model.value);
        node.graph?.setDirtyCanvas?.(true, true);
    }

    const beforeQueued = control.beforeQueued;
    control.beforeQueued = function () {
        const result = beforeQueued?.apply(this, arguments);
        ensureSelection();
        return result;
    };
    const serializeValue = model.serializeValue;
    model.serializeValue = function () {
        ensureSelection();
        return serializeValue ? serializeValue.apply(this, arguments) : this.value;
    };
    installed.set(model, ensureSelection);
    return ensureSelection;
}
