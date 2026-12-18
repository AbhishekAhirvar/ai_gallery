"""Bounded image preprocessing. Only the caller runs inference or touches Streamlit."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from time import perf_counter

from config import IMAGE_BATCH_SIZE, PREPROCESSING_WORKERS, MAX_IMAGE_SIZE
from utils.image_utils import decode_image, resize_image


def decode_file(photo):
    image = decode_image(photo.read())
    if image is None:
        raise ValueError("Image could not be decoded")
    return resize_image(image, max_size=MAX_IMAGE_SIZE)


@dataclass
class BatchResult:
    embeddings: list = field(default_factory=list)
    no_face: list = field(default_factory=list)
    failed: list = field(default_factory=list)
    detection_seconds: float = 0.0


def process_batches(files, detector, progress, batch_size=IMAGE_BATCH_SIZE,
                    workers=PREPROCESSING_WORKERS, decode=decode_file):
    """Overlap disk reads with inference and preserve upload order for clustering."""
    if min(workers, batch_size) < 1:
        raise ValueError("Invalid batch configuration")
    result = BatchResult()
    source = iter(files)
    pending = deque()
    images, names = [], []

    def flush():
        if not images:
            return
        start = perf_counter()
        faces = detector.extract_embeddings(images, names)
        result.detection_seconds += perf_counter() - start
        result.embeddings.extend(faces)
        found = {face.filename for face in faces}
        failed = set(getattr(detector, "failed_files", ())) - found
        result.no_face.extend(n for n in names if n not in found and n not in failed)
        result.failed.extend(n for n in names if n in failed)
        images.clear()
        names.clear()

    with ThreadPoolExecutor(max_workers=workers) as pool:
        def enqueue():
            photo = next(source, None)
            if photo is not None:
                pending.append((photo.filename, pool.submit(decode, photo)))

        # Futures hold decoded arrays until consumed. Never queue the entire upload.
        for _ in range(2 * workers):
            enqueue()
        done = 0
        while pending:
            name, future = pending.popleft()
            enqueue()
            try:
                image = future.result()
            except Exception:
                result.failed.append(name)
            else:
                images.append(image)
                names.append(name)
            done += 1
            if len(images) == batch_size or not pending:
                flush()
                progress(done)
    return result
