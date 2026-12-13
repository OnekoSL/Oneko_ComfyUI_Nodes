const oldPeople = new Map([
    ["Person links", "Links"], ["Person mittig", "Mitte"], ["Person rechts", "Rechts"],
]);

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
function labelReferences(node, restoreRoles = false) {
    for (const input of node.inputs ?? []) {
        const image = /^references\.image_(\d+)$/.exec(input.name);
        if (image) input.label = `Bild ${image[1]}`;
    }
    for (const widget of node.widgets) {
        const position = /^references\.position_(\d+)$/.exec(widget.name);
        if (position) widget.label = `Position für Bild ${position[1]}`;
        const role = /^references\.role_(\d+)$/.exec(widget.name);
        if (!role) continue;
        widget.label = `Rolle für Bild ${role[1]}`;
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
    // Leave room for the scene and the long Ollama tag on newly added nodes.
    if (!configuringGraph() && node.size && node.setSize) {
        node.setSize([Math.max(node.size[0], 640), Math.max(node.size[1], 690)]);
    }
    labelReferences(node);
    const configure = node.configure;
    if (configure && node.outputs?.length === 7) {
        node.configure = function (data, ...args) {
            return configure.call(this, migrateReferenceInputs(data, this.outputs), ...args);
        };
    }
    const onConfigure = node.onConfigure;
    node.onConfigure = function (...args) {
        const result = onConfigure?.apply(this, args);
        labelReferences(this, true);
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
            const roles = new Map(node.widgets
                .filter(widget => /^references\.(role|position)_\d+$/.test(widget.name))
                .map(widget => [widget.name, widget.value]));
            value.set.call(this, next);
            for (const widget of node.widgets) {
                if (roles.has(widget.name)) widget.value = roles.get(widget.name);
            }
            labelReferences(node, true);
            if (Number.isFinite(extraHeight) && node.setSize) {
                node.setSize([node.size[0], node.computeSize()[1] + Math.max(0, extraHeight)]);
            }
        },
    });
}
