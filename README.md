## RMBG 2.0 Background Remover

Gradio app for removing image backgrounds with the `briaai/RMBG-2.0` segmentation model.

## Description

This project provides a local web UI for background removal.

- Upload an image in the browser.
- Optionally crop it before processing.
- Run RMBG-2.0 inference on CPU or GPU.
- Preview the result with a before/after slider.
- Download the final transparent PNG.

The model is loaded from Hugging Face on first run, so the first startup may take longer while weights are downloaded.

## Requirements

- Python `3.12+`
- Internet access on first run to download the model
- Optional NVIDIA GPU for faster inference

## How To Run

1. Create a virtual environment.
2. Activate it.
3. Install dependencies.
4. Start the Gradio app.

### Linux / macOS

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

### Windows PowerShell

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:7860` in your browser.

## Runtime Options

You can control runtime behavior with environment variables:

- `RMBG_IMAGE_SIZE`: inference resolution, default `768`
- `RMBG_THREADS`: CPU thread count when running on CPU

Example:

```bash
RMBG_IMAGE_SIZE=1024 RMBG_THREADS=8 python app.py
```

If port `7860` is already in use, set Gradio's port before running:

```bash
GRADIO_SERVER_PORT=7861 python app.py
```

## How It Works

1. Upload an image.
2. Optionally crop it with the built-in editor.
3. Click **Submit**.
4. The app preprocesses the image and runs RMBG-2.0.
5. The predicted mask is applied as the alpha channel.
6. The app shows a before/after preview and a downloadable PNG.

## Output

- Preview comparison in the browser
- Transparent PNG result
- Status message showing the device and image size used

## Troubleshooting

- Slow first run: model weights are being downloaded.
- CPU is slow: reduce `RMBG_IMAGE_SIZE` or set `RMBG_THREADS`.
- Port conflict: use `GRADIO_SERVER_PORT=7861 python app.py`.
- Missing CUDA: the app automatically falls back to CPU.

## Process Diagram

```text
[Input Image]
     |
     v
[Crop in ImageEditor (optional)]
     |
     v
[Preprocess: resize + normalize]
     |
     v
[RMBG-2.0 Inference]
     |
     v
[Mask Postprocess + resize back]
     |
     v
[Apply alpha -> RGBA PNG]
     |
     +--> [Before/After Slider Preview]
     |
     +--> [Download Transparent PNG]
```
