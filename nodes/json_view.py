from comfy_api.latest import io


class OnekoJSONView(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="OnekoJSONView",
            display_name="JSON View (Oneko)",
            category="Oneko/10 Utilities",
            description="Inspect JSON in a collapsible tree and pass the original text through unchanged.",
            search_aliases=["JSON viewer", "show JSON", "JSON preview", "MOSS layout"],
            inputs=[io.String.Input("text", force_input=True)],
            outputs=[io.String.Output(display_name="text")],
            is_output_node=True,
        )

    @classmethod
    def execute(cls, text):
        return io.NodeOutput(text, ui={"json_view": [text]})


NODE_CLASS_MAPPINGS = {"OnekoJSONView": OnekoJSONView}
NODE_DISPLAY_NAME_MAPPINGS = {"OnekoJSONView": "JSON View (Oneko)"}
