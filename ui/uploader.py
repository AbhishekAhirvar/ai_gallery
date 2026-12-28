"""Album intake and explicit processing action."""
from pathlib import Path

import streamlit as st

from config import SUPPORTED_UPLOAD_TYPES

COVER = Path(__file__).with_name("album-cover.jpg")


def render_upload_section():
    with st.container(key="upload_workspace"):
        intake, cover = st.columns([6, 5], gap="large", vertical_alignment="center")
        with intake:
            st.title("Find your people in every photo.")
            st.write("Add a wedding album, review photos grouped by face, and download each person’s original images.")
            uploads = st.file_uploader(
                "Wedding album",
                type=SUPPORTED_UPLOAD_TYPES,
                accept_multiple_files=True,
                key="file_uploader",
            )
            st.caption("Choose a ZIP archive or individual JPG, PNG, BMP, TIFF or WebP files.")
            start = st.button("Group photos", type="primary", disabled=not uploads)
        with cover:
            if COVER.is_file():
                with st.container(key="cover"):
                    st.image(str(COVER), width="stretch")
                    st.caption("Illustrative wedding photograph")
    return uploads if start else None
