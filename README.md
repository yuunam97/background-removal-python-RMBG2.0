## RMBG 2.0 Background Remover

Simple Gradio app for background removal using `briaai/RMBG-2.0`.

## Quick Start

1. Create and activate a virtual environment.
2. Install dependencies.
3. Run the app.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Open: `http://0.0.0.0:7860`

If port `7860` is busy, run:

```bash
GRADIO_SERVER_PORT=7861 python app.py
```

## How It Works

1. Upload an image.
2. (Optional) Crop it with the crop tool.
3. Click **Submit**.
4. Model predicts a foreground mask.
5. App applies mask as alpha channel.
6. You compare before/after and download transparent PNG.

## Process Diagram (Non-Mermaid)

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
