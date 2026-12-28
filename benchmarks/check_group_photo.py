"""Run the installed InsightFace model against the project's generated cover photo."""

import tempfile
from pathlib import Path

from services.batches import decode_file
from services.face_clusterer import FaceClusterer
from services.face_detector import FaceDetector
from services.file_handler import ImageFile


def main():
    cover = Path(__file__).resolve().parents[1] / "ui" / "album-cover.jpg"
    photo = ImageFile(cover.name, str(cover))
    with tempfile.TemporaryDirectory(prefix="vowscan-group-photo-") as directory:
        detector = FaceDetector(thumbnail_dir=directory)
        faces = detector.extract_embeddings([decode_file(photo)], [photo.filename])
        albums, review = FaceClusterer().cluster(faces)

    print(f"Detected faces: {len(faces)}")
    print(f"Automatic albums: {len(albums)}")
    print(f"Faces for manual review: {len(review)}")
    assert len(faces) == 4, "Expected all four faces in the cover illustration"
    assert not albums, "One photo of four distinct people cannot establish an automatic album"
    assert {id(face) for face in review} == {id(face) for face in faces}


if __name__ == "__main__":
    main()
