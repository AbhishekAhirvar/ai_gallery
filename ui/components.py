"""Shared style and header for the VowScan workspace."""
from pathlib import Path

import streamlit as st

CSS = Path(__file__).with_name("gallery.css")


def apply_custom_css():
    st.html(f"<style>{CSS.read_text(encoding='utf-8')}</style>")


def render_header():
    st.html("""
        <div class="vow-masthead">
            <span class="vow-wordmark">VowScan<span>.</span></span>
            <span>Wedding photo organizer</span>
        </div>
    """)
