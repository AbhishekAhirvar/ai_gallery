# VowScan architecture

The Streamlit app owns the current album, progress and navigation. Recognition and clustering live in service modules. `app.py` passes the service results to the UI in `ui/`.

| Stage | Current behavior | Source |
| --- | --- | --- |
| Intake | Accept supported files and ZIP entries. Store originals under unique filenames in a per-session temporary directory. | `services/file_handler.py` |
| Decode | Decode images in a bounded thread pool and preserve input order for inference. Resize to a maximum long side of 640 pixels using the current configuration. | `services/batches.py`, `utils/image_utils.py` |
| Detect and recognize | InsightFace detects faces and builds embeddings. The installed ONNX Runtime determines provider availability. Keep failed photos separate from photos with no detected face. | `services/face_detector.py` |
| Cluster | Normalize embeddings and group them with HDBSCAN. Send proposals with detections from the same photo to review. Unassigned detections remain available for manual review. | `services/face_clusterer.py` |
| Review and export | Display people and photo pages. Users can rename albums, assign unmatched faces and download originals. ZIP generation starts when requested. | `ui/gallery.py`, `services/file_handler.py` |

## Capacity and troubleshooting

- **First run stalls during model initialization.** Confirm the host can download `buffalo_l` and can write to the InsightFace cache.
- **Photos fail to decode.** Open the originals in another viewer or re-export them, then try a small ZIP to isolate the file.
- **A face is missing or in the wrong album.** Inspect unmatched photos and verify each album manually. Keep one known set of photos for repeatable checks when changing the algorithm.
- **Memory grows during processing.** The defaults are four decode workers, 64 decoded images per inference batch and a separate 32-face recognition batch. Tune these independently in `config.py` and measure on the target hardware. Input limits and temporary disk use remain separate from decode buffering.
- **Memory grows during export.** ZIP creation streams original files into an in-memory archive. Large exports can still consume memory even though gallery pages are bounded.
- **Deploying the app beyond localhost.** Define upload limits and retention for the host. A per-file Streamlit limit does not bound total expanded ZIP size. The current app is meant for a trusted local workflow.

See the [benchmark notes](../benchmarks/README.md) for experimental scripts. Archived documents describe earlier versions and may use different defaults.
