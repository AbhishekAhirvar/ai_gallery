# AI Gallery

Group an event album by face, inspect the matches, and download selected photos as a ZIP. One group can contain several people by mistake, and one person can appear in several groups. Review the matches before sharing an album.

## Run locally

Use Python 3.12. Run these commands from the repository root.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py --server.address 127.0.0.1
```

Open [the local gallery](http://127.0.0.1:8501). Start with a few photos of the same people, then try a ZIP containing folders. The first analysis downloads InsightFace’s `buffalo_l` model pack. Allow extra time and disk space for that download. macOS uses CPU ONNX Runtime. For CPU-only Linux, replace the GPU runtime line with `onnxruntime==1.23.2` before installing. Check the model provider’s license before commercial use.

## Where to look when a photo is missing

| Stage | What happens | First place to check |
| --- | --- | --- |
| Upload | Images and ZIP entries receive unique filenames in temporary storage. | `services/file_handler.py` |
| Decode | Workers prepare images in parallel and return them in upload order. | `services/batches.py` |
| Recognition | The detector finds faces and builds embeddings. A failed image is tracked separately from an image with no face. | `services/face_detector.py` |
| Grouping | HDBSCAN groups normalized embeddings. Some faces can remain unassigned. | `services/face_clusterer.py` |

For memory pressure, lower `IMAGE_BATCH_SIZE` (64) or `PREPROCESSING_WORKERS` (4) in `config.py`. Recognition uses a separate batch size. Use photos you have permission to process. The running server handles the uploads and creates temporary files and thumbnails.

## Test

```sh
python -m pip install 'pytest>=8,<9'
python -m pytest -q tests
```

The tests use synthetic images and embeddings. They cover ZIP extraction, cleanup, corrupt images, ordered processing, partial batches and clustering. The scripts in `experiments/` are separate model experiments.
