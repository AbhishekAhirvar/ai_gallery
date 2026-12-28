# VowScan · AI Gallery

Sort a wedding album by face, review the matches, and download a ZIP of the original photos for each person.

## Run locally

Use Python 3.12. From this directory:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py --server.address 127.0.0.1
```

Open [VowScan in your browser](http://127.0.0.1:8501). macOS uses CPU ONNX Runtime. The requirements select the GPU package on other platforms. For CPU-only Linux, remove the GPU runtime requirement from your install input and install `onnxruntime==1.23.2`. Check the [InsightFace model license](https://github.com/deepinsight/insightface#license) before using the downloaded models commercially.

The first analysis downloads the InsightFace `buffalo_l` models. Allow time and disk space for this first run. Install libjpeg-turbo on the machine for optional faster JPEG decoding. The app can fall back to another decoder.

## Sort an album

1. Select a ZIP archive or add individual photos. Supported formats include JPEG, PNG, BMP, TIFF and WebP.
2. Select **Group photos**. The progress bar reports how many images have finished processing.
3. Open a person’s album to review photos, rename the album, or download an original. Use **Review unmatched photos** to name detected faces that could not be grouped.
4. Select **Prepare ZIP** to build an export on demand, then **Download ZIP**.

A person can appear in multiple albums, and an album can contain incorrect matches. VowScan sends a proposed match to review if it includes multiple face detections from one photo. Verify results before sharing them. Start with a small set of known photos.

The Streamlit server processes uploaded photos and keeps temporary files for the session. **Start over** clears the current album’s temporary workspace. Only upload photos you have permission to process.

## Maintain the project

- [Architecture and troubleshooting](docs/ARCHITECTURE.md) explains the active app, services and limits.
- [Grouping evaluation](docs/GROUPING_EVALUATION.md) reproduces the four-person review case and defines what to measure on representative albums.
- [Benchmark notes](benchmarks/README.md) and [historical documents](docs/archive) record experiments. CPU and GPU results depend on the machine and workload.
- The [standalone benchmark dashboard](dashboard/README_DASHBOARD.md) is separate from the active Streamlit UI.

```sh
python -m pip install 'pytest>=8,<9'
python -m pytest -q tests
```

Tests use synthetic data and cover batch processing, cleanup, clustering and gallery navigation without downloading recognition models.
