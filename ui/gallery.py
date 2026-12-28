"""Review people, inspect their photos and download original files."""
from pathlib import Path

import cv2
import streamlit as st

from config import MAX_IMAGE_SIZE
from services.face_clusterer import PersonCluster
from utils.image_utils import decode_image, resize_image

PAGE_SIZE = 12



def photo_count(filenames):
    count = len(filenames)
    return f"{count} photo" if count == 1 else f"{count} photos"

def visible_items(items, key):
    pages = max(1, (len(items) + PAGE_SIZE - 1) // PAGE_SIZE)
    if pages == 1:
        return items
    # Filtered results can have fewer pages than the previous query.
    if st.session_state.get(key, 1) > pages:
        st.session_state[key] = 1
    page = st.selectbox("Page", range(1, pages + 1),
                        format_func=lambda value: f"{value} of {pages}", key=key)
    first = (page - 1) * PAGE_SIZE
    return items[first:first + PAGE_SIZE]


def navigate(album=None, photo=None, review=False):
    st.session_state.active_album = album
    st.session_state.active_photo = photo
    st.session_state.review_album = review
    st.session_state.pop("ready_download", None)
    st.rerun()


def show_image(source):
    if source is not None:
        st.image(source, width="stretch")
    else:
        st.caption("Preview unavailable")


def thumbnail(path):
    return path if path and Path(path).is_file() else None


def download_album(file_handler, filenames, name):
    # Prepare on demand. A single ZIP stays available until navigation or assignment.
    signature = (name, tuple(filenames))
    ready = st.session_state.get("ready_download")
    if ready and ready[0] == signature:
        st.download_button("Download ZIP", ready[1], file_name=f"{name}.zip",
                           mime="application/zip", on_click="ignore", type="primary")
    elif st.button("Prepare ZIP", type="primary", disabled=not filenames):
        with st.spinner("Preparing the original photos…"):
            archive = file_handler.create_zip(filenames, name).getvalue()
            st.session_state.ready_download = (signature, archive)
        st.rerun()


def render_gallery(clusters, file_handler, unidentified_filenames, unclustered_embeddings):
    if st.session_state.get("review_album"):
        render_review(clusters, unidentified_filenames, unclustered_embeddings, file_handler)
        return
    album = st.session_state.get("active_album")
    if album is not None:
        render_album(clusters, album, file_handler)
        return

    title, action = st.columns([5, 1], vertical_alignment="center")
    title.title("People")
    if action.button("Start over", width="stretch"):
        file_handler.cleanup()
        st.session_state.clear()
        st.rerun()
    total = st.session_state.get("processed_photo_count", 0)
    st.write(f"**{len(clusters)}** people grouped · **{total}** photos processed")
    st.caption("Check album matches before sharing. The same person may appear in multiple albums.")
    if unidentified_filenames:
        count = len(unclustered_embeddings)
        if count:
            st.info(f"{count} {'face needs' if count == 1 else 'faces need'} review before grouping.")
        if st.button(f"Review unmatched photos ({len(unidentified_filenames)})", type="primary" if not clusters else "secondary"):
            navigate(review=True)
    st.divider()

    if not clusters:
        if unidentified_filenames:
            st.caption("Open unmatched photos to review the album.")
        else:
            st.info("No albums were created. Select Start over to try another set of photos.")
        return

    query = st.text_input("Find a person", placeholder="Search album names").strip().casefold()
    matches = [(index, cluster) for index, cluster in enumerate(clusters) if query in cluster.label.casefold()]
    if not matches:
        st.info("No albums match that name.")
        return
    columns = st.columns(4)
    for position, (index, cluster) in enumerate(visible_items(matches, "people_page")):
        with columns[position % 4]:
            show_image(thumbnail(cluster.thumbnail_path))
            st.caption(photo_count(cluster.filenames))
            if st.button(f"Open {cluster.label}", key=f"person_{index}", width="stretch"):
                navigate(album=index)


def render_album(clusters, index, file_handler):
    cluster = clusters[index]
    filename = st.session_state.get("active_photo")
    if filename in cluster.filenames:
        render_photo(clusters, index, filename, file_handler)
        return
    if st.button("Back to people"):
        navigate()
    st.header(cluster.label)
    st.caption(photo_count(cluster.filenames))
    with st.form(f"rename_{index}"):
        name = st.text_input("Album name", value=cluster.label, max_chars=80).strip()
        if st.form_submit_button("Save name"):
            if name:
                cluster.label = name
                st.rerun()
            st.warning("Enter a name before saving.")
    download_album(file_handler, cluster.filenames, cluster.label)
    st.divider()

    columns = st.columns(4)
    for position, name in enumerate(visible_items(cluster.filenames, f"album_page_{index}")):
        with columns[position % 4]:
            show_image(file_handler.get_thumbnail_image(name) or file_handler.get_medium_image(name))
            if st.button(name, key=f"photo_{index}_{name}", width="stretch"):
                navigate(album=index, photo=name)


def render_photo(clusters, index, filename, file_handler):
    cluster = clusters[index]
    if st.button("Back to album"):
        navigate(album=index)
    current = cluster.filenames.index(filename)
    count = len(cluster.filenames)
    st.header(filename)
    st.caption(f"Photo {current + 1} of {count}")
    previous, following, _ = st.columns([1, 1, 2])
    if previous.button("Previous photo", disabled=current == 0, width="stretch"):
        navigate(album=index, photo=cluster.filenames[current - 1])
    if following.button("Next photo", disabled=current + 1 == count, width="stretch"):
        navigate(album=index, photo=cluster.filenames[current + 1])
    original = file_handler.get_image(filename)
    show_image(file_handler.get_medium_image(filename) or original)
    if original:
        st.download_button("Download original", original, file_name=filename,
                           mime="application/octet-stream", on_click="ignore")
    related = [(other_index, other) for other_index, other in enumerate(clusters)
               if other_index != index and filename in other.filenames]
    if related:
        st.subheader("Also in this photo")
        for other_index, other in related:
            if st.button(f"Open {other.label}", key=f"related_{other_index}"):
                navigate(album=other_index)


def review_preview(file_handler, filename, faces):
    data = file_handler.get_image(filename)
    if not data:
        return None
    image = decode_image(data)
    if image is None:
        return None
    # Use the same input size as the detector so its coordinates align.
    image = resize_image(image, max_size=MAX_IMAGE_SIZE)
    for face in faces:
        if face.facial_area:
            box = face.facial_area
            x, y = box["x"], box["y"]
            cv2.rectangle(image, (x, y), (x + box["w"], y + box["h"]), (30, 82, 224), 2)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def assign_faces(clusters, assignments):
    for face, name in assignments:
        target = next((cluster for cluster in clusters
                       if cluster.label.strip().casefold() == name.casefold()), None)
        if target is None:
            clusters.append(PersonCluster(name, [face.filename], face.thumbnail_path, [face]))
            continue
        if face.filename not in target.filenames:
            target.filenames.append(face.filename)
        if target.embeddings is None:
            target.embeddings = []
        if all(existing is not face for existing in target.embeddings):
            target.embeddings.append(face)


def render_review(clusters, filenames, faces, file_handler):
    if st.button("Back to people"):
        navigate()
    st.header("Unmatched photos")
    st.write(f"{len(filenames)} photos to review")
    if faces:
        st.caption("Assign a face to an album by entering a name. Photos can also contain faces that could not be assigned confidently.")
    elif filenames:
        st.caption("These photos have no detected faces. You can still preview or download them.")
    if notice := st.session_state.pop("assignment_notice", None):
        st.success(notice)
    download_album(file_handler, filenames, "unmatched")
    if faces:
        st.subheader("Name detected faces")
        visible_faces = visible_items(faces, "face_review_page")
        with st.form("name_faces", clear_on_submit=True):
            assignments = []
            for face in visible_faces:
                preview, field = st.columns([1, 2], vertical_alignment="center")
                with preview:
                    show_image(thumbnail(face.thumbnail_path))
                with field:
                    st.caption(face.filename)
                    key = f"face_name_{face.filename}_{face.face_index}"
                    name = st.text_input("Album name", key=key, max_chars=80).strip()
                    if name:
                        assignments.append((face, name))
            if st.form_submit_button("Save assignments", type="primary"):
                if assignments:
                    assign_faces(clusters, assignments)
                    assigned_ids = {id(face) for face, _ in assignments}
                    remaining = [face for face in faces if id(face) not in assigned_ids]
                    moved = {face.filename for face, _ in assignments} - {face.filename for face in remaining}
                    st.session_state.unclustered_embeddings = remaining
                    st.session_state.no_face_filenames = [name for name in filenames if name not in moved]
                    st.session_state.assignment_notice = f"Saved {len(assignments)} assignments."
                    st.rerun()
                st.warning("Enter at least one album name.")

    st.subheader("Photo previews")
    if not filenames:
        st.info("All unmatched photos have been reviewed.")
        return
    for filename in visible_items(filenames, "unmatched_photo_page"):
        with st.expander(filename):
            show_image(review_preview(file_handler, filename, [face for face in faces if face.filename == filename]))
