export function preserveReferenceRoles(node, configuringGraph) {
    const count = node.widgets?.find(widget => widget.name === "references");
    const value = count && Object.getOwnPropertyDescriptor(count, "value");
    if (!value?.set || !value.configurable) return;

    // DynamicCombo rebuilds its widgets on resize. Keep the roles of the surviving sockets.
    Object.defineProperty(count, "value", {
        ...value,
        set(next) {
            if (configuringGraph() || next === value.get.call(this)) {
                value.set.call(this, next);
                return;
            }
            const roles = new Map(node.widgets
                .filter(widget => widget.name.startsWith("references.role_"))
                .map(widget => [widget.name, widget.value]));
            value.set.call(this, next);
            for (const widget of node.widgets) {
                if (roles.has(widget.name)) widget.value = roles.get(widget.name);
            }
        },
    });
}
