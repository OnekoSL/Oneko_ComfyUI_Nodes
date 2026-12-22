from contextlib import ExitStack
import json
import logging
import os
from pathlib import Path
import tempfile
import time

from PIL import Image

import folder_paths
from comfy.cli_args import args
from comfy_api.latest import io, ui


EXTENSIONS = {"PNG": "png", "WebP": "webp", "JPEG": "jpg"}
ATTEMPTS = 3


def _encoder_options(cls, image, format, quality, png_compression):
    if format == "PNG":
        return {"compress_level": png_compression, "pnginfo": ui.ImageSaveHelper._create_png_metadata(cls)}, {}

    options = {"quality": quality}
    sidecars = {}
    if format == "WebP":
        options["lossless"] = quality == 100
        options["exact"] = True
    else:
        options["subsampling"] = 0

    if args.disable_metadata or not cls.hidden:
        return options, sidecars

    exif = ui.ImageSaveHelper._create_webp_metadata(image, cls).tobytes()
    extra = cls.hidden.extra_pnginfo or {}
    if format == "JPEG":
        # The ComfyUI frontend can import workflow JSON even without a JPEG reader.
        if "workflow" in extra:
            sidecars[".workflow.json"] = extra["workflow"]
        if len(exif) > 65533:  # JPEG APP1 has a two-byte length including the length field.
            sidecars[".metadata.json"] = {"prompt": cls.hidden.prompt, **extra}
            return options, sidecars
    options["exif"] = exif
    return options, sidecars


def _publish(temp, target, sidecars):
    with ExitStack() as rollback:
        for suffix, data in sidecars.items():
            path = target.with_suffix(suffix)
            with path.open("x", encoding="utf-8") as stream:
                rollback.callback(path.unlink, missing_ok=True)
                json.dump(data, stream, ensure_ascii=False)
                stream.flush()
                os.fsync(stream.fileno())
        # rename never replaces an existing file on Windows. POSIX rename would.
        if os.name == "nt":
            os.rename(temp, target)
        else:
            os.link(temp, target)
        rollback.pop_all()


def _save_one(image, directory, name, counter, format, options, sidecars):
    stream = tempfile.NamedTemporaryFile(dir=directory, suffix=".part", delete=False)
    temp = Path(stream.name)
    try:
        with stream:
            image.save(stream, format=format.upper(), **options)
            stream.flush()
            os.fsync(stream.fileno())
        with Image.open(temp) as check:
            check.load()
            if check.size != image.size or check.format != format.upper():
                raise OSError("Bildformat oder Abmessungen stimmen nach dem Schreiben nicht überein")
        size = temp.stat().st_size
        while True:
            target = Path(directory) / f"{name}_{counter:05}_.{EXTENSIONS[format]}"
            try:
                _publish(temp, target, sidecars)
            except FileExistsError:
                counter += 1
                continue
            return target.name, counter, size
    finally:
        temp.unlink(missing_ok=True)


class OnekoSaveImage(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="OnekoSaveImage",
            display_name="Save Image (Oneko)",
            category="Oneko/06 Image/Save",
            description="Save and verify each image, browse the saved files and pass the original batch through.",
            search_aliases=["Oneko Save Image", "Bild speichern", "PNG", "WebP", "JPEG"],
            inputs=[
                io.Image.Input("images"),
                io.String.Input("filename_prefix", default="Oneko/Bild", dynamic_prompts=False,
                                tooltip="Unterordner und Dateipräfix, z. B. bild/moss_04. Unterstützt %batch_num%."),
                io.Combo.Input("format", options=list(EXTENSIONS), default="PNG"),
                io.Int.Input("quality", default=95, min=1, max=100,
                             tooltip="JPEG und WebP. Bei 100 speichert WebP verlustfrei."),
                io.Int.Input("png_compression", default=4, min=0, max=9,
                             tooltip="PNG ist immer verlustfrei. Höhere Werte benötigen mehr Rechenzeit."),
            ],
            outputs=[io.Image.Output(display_name="images")],
            is_output_node=True,
            not_idempotent=True,
        )

    @classmethod
    def fingerprint_inputs(cls, **kwargs):
        return float("nan")

    @classmethod
    def execute(cls, images, filename_prefix="Oneko/Bild", format="PNG", quality=95, png_compression=4):
        if format not in EXTENSIONS or not 1 <= quality <= 100 or not 0 <= png_compression <= 9:
            raise ValueError("Ungültiges Bildformat, Qualität oder PNG-Kompression.")
        if images.ndim != 4 or min(images.shape) == 0 or images.shape[-1] not in (1, 3, 4):
            raise ValueError("Ein nicht leerer IMAGE-Batch mit 1, 3 oder 4 Kanälen ist erforderlich.")
        prefix = filename_prefix.replace("\\", "/").strip()
        if not prefix or ":" in prefix or any(part in ("", ".", "..") for part in prefix.split("/")):
            raise ValueError("Das Präfix muss ein relativer Pfad im Ausgabeordner sein.")

        root = folder_paths.get_output_directory()
        extra = cls.hidden.extra_pnginfo if cls.hidden else None
        workflow = (extra or {}).get("workflow")
        workflow_id = workflow.get("id") if isinstance(workflow, dict) else None
        saved = []
        counter = 1
        for index, frame in enumerate(images):
            frame = frame.detach().cpu().float()
            if frame.shape[-1] == 1:
                frame = frame.squeeze(-1)
            image = ui.ImageSaveHelper._convert_tensor_to_pil(frame)
            if format == "JPEG" and image.mode == "RGBA":
                rgb = Image.new("RGB", image.size, "white")
                rgb.paste(image, mask=image.getchannel("A"))
                image = rgb
            options, sidecars = _encoder_options(cls, image, format, quality, png_compression)
            for attempt in range(1, ATTEMPTS + 1):
                try:
                    if index == 0 or "%batch_num%" in prefix or attempt > 1:
                        folder, name, start, subfolder, _ = folder_paths.get_save_image_path(
                            prefix.replace("%batch_num%", str(index)), root, image.width, image.height
                        )
                        counter = max(counter, start)
                    filename, counter, size = _save_one(image, folder, name, counter, format, options, sidecars)
                    break
                except OSError as error:
                    if attempt == ATTEMPTS:
                        raise OSError(f"{prefix}, Bild {index + 1}/{len(images)} nach {attempt} Versuchen "
                                      f"nicht gespeichert. Bereits gespeichert: {len(saved)}. {error}") from error
                    logging.warning("Oneko Save Image: %s, Versuch %d: %s", prefix, attempt, error)
                    time.sleep(0.2 * attempt)
            saved.append({
                "filename": filename, "subfolder": subfolder.replace("\\", "/"), "type": "output",
                "metadata": {"kind": "image", "width": image.width, "height": image.height},
                "oneko": {"bytes": size, "attempt": attempt, "prefix": prefix, "sidecars": list(sidecars),
                          "workflow_id": workflow_id},
            })
            counter += 1
        return io.NodeOutput(images, ui={"images": saved})


NODE_CLASS_MAPPINGS = {"OnekoSaveImage": OnekoSaveImage}
NODE_DISPLAY_NAME_MAPPINGS = {"OnekoSaveImage": "Save Image (Oneko)"}
