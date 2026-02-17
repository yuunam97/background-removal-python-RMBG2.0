import os
import tempfile
from typing import Any, Optional, Tuple, cast

import gradio as gr
import torch
from PIL import Image
from torchvision import transforms
from transformers import AutoModelForImageSegmentation


MODEL_ID = "briaai/RMBG-2.0"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TORCH_DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32
IMAGE_SIZE = int(os.getenv("RMBG_IMAGE_SIZE", "768"))


def _configure_cpu_threads() -> None:
    threads = int(os.getenv("RMBG_THREADS", "0"))
    if threads > 0 and DEVICE == "cpu":
        torch.set_num_threads(threads)
        torch.set_num_interop_threads(max(1, threads // 2))


def _get_image_slider_component():
    if hasattr(gr, "ImageSlider"):
        return gr.ImageSlider
    try:
        from gradio_imageslider import ImageSlider

        return ImageSlider
    except Exception as exc:
        raise RuntimeError(
            "Image slider component not found. Install `gradio-imageslider` or upgrade Gradio."
        ) from exc


def _build_output_image_component() -> gr.Image:
    try:
        kwargs: dict[str, Any] = {
            "type": "pil",
            "label": "Output (transparent PNG)",
            "show_download_button": True,
        }
        return gr.Image(**kwargs)
    except TypeError:
        return gr.Image(type="pil", label="Output (transparent PNG)")


_configure_cpu_threads()

_transform = transforms.Compose(
    [
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]
)

_model: Optional[Any] = None


def load_model() -> AutoModelForImageSegmentation:
    global _model
    if _model is None:
        model = AutoModelForImageSegmentation.from_pretrained(
            MODEL_ID,
            trust_remote_code=True,
        )
        model = model.to(DEVICE)
        if DEVICE == "cuda" and TORCH_DTYPE == torch.float16:
            model = model.half()
        model.eval()
        _model = model
    return cast(AutoModelForImageSegmentation, _model)


def remove_background(
    editor_value: Optional[dict],
) -> Tuple[Optional[list], Optional[Image.Image], Optional[str], str]:
    if editor_value is None:
        return None, None, None, "Please upload an image first."

    input_image = (
        editor_value.get("composite")
        if isinstance(editor_value, dict)
        else editor_value
    )
    if input_image is None:
        return None, None, None, "Please upload an image first."

    model = load_model()
    model_any = cast(Any, model)
    original = input_image.convert("RGB")
    original_size = original.size

    input_tensor = (
        cast(Any, _transform(original)).unsqueeze(0).to(DEVICE, dtype=TORCH_DTYPE)
    )

    with torch.inference_mode():
        pred = model_any(input_tensor)[-1].sigmoid().cpu()[0, 0]

    mask = transforms.ToPILImage()(pred).resize(original_size, Image.Resampling.LANCZOS)

    output_rgba = original.copy()
    output_rgba.putalpha(mask)

    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".png")
    temp_file.close()
    output_rgba.save(temp_file.name)

    white_bg = Image.new("RGB", original_size, (255, 255, 255))
    white_bg.paste(output_rgba, mask=output_rgba.split()[3])
    comparison = [original, white_bg]
    message = f"Done. Processed on {DEVICE.upper()} at {IMAGE_SIZE}x{IMAGE_SIZE}."
    return comparison, output_rgba, temp_file.name, message


def build_ui() -> gr.Blocks:
    ImageSlider = _get_image_slider_component()

    with gr.Blocks(title="RMBG 2.0 - Background Remover") as demo:
        gr.Markdown("## RMBG 2.0 Background Remover")
        gr.Markdown(
            "Upload an image, click **Submit**, compare before/after with the slider, then download PNG."
        )

        with gr.Row():
            input_image = gr.ImageEditor(
                type="pil",
                label="Input image (use crop tool to crop before submitting)",
                transforms=["crop"],
            )
            output_image = _build_output_image_component()

        submit_btn = gr.Button("Submit", variant="primary")

        comparison = ImageSlider(label="Before / After", interactive=False)
        download_file = gr.File(label="Download result PNG")
        status = gr.Textbox(label="Status", interactive=False)

        submit_btn.click(
            fn=remove_background,
            inputs=[input_image],
            outputs=[comparison, output_image, download_file, status],
        )

    return demo


if __name__ == "__main__":
    app = build_ui()
    app.queue(default_concurrency_limit=1, max_size=4)
    app.launch(server_name="0.0.0.0", server_port=7860, show_error=True)
