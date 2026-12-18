"""
VowScan - Wedding Photo Gallery with Face Search
Main application entry point.
"""

import streamlit as st
import time

# Set page config
st.set_page_config(
    page_title="VowScan",
    page_icon="💒",
    layout="wide",
    initial_sidebar_state="collapsed"
)

from services.face_detector import FaceDetector
from services.face_clusterer import FaceClusterer
from services.file_handler import FileHandler
from ui.gallery import render_gallery
from ui.uploader import render_upload_section
from ui.components import apply_custom_css, render_header
from services.batches import process_batches


def init_session_state():
    if 'file_handler' not in st.session_state:
        st.session_state.file_handler = FileHandler()
    if 'processed' not in st.session_state:
        st.session_state.processed = False
    if 'clusters' not in st.session_state:
        st.session_state.clusters = []
    if 'no_face_filenames' not in st.session_state:
        st.session_state.no_face_filenames = []
    if 'unclustered_embeddings' not in st.session_state:
        st.session_state.unclustered_embeddings = []
    if 'upload_id' not in st.session_state:
        st.session_state.upload_id = None
    if 'current_view' not in st.session_state:
        st.session_state.current_view = 'gallery'


def main():
    init_session_state()
    apply_custom_css()
    render_header()
    
    # Logic: Upload -> Auto Process -> Show Gallery
    
    # If not processed, show uploader
    if not st.session_state.processed:
        uploaded_files = render_upload_section()
        
        # Auto-process if files are present AND different from last upload
        if uploaded_files:
            # Create unique ID based on file names and sizes
            current_upload_id = hash(tuple((f.name, f.size) for f in uploaded_files))
            
            # Only process if this is a new upload
            if st.session_state.upload_id != current_upload_id:
                st.session_state.upload_id = current_upload_id
                process_photos(uploaded_files)
    
    else:
        if st.session_state.get('failed_count'):
            st.warning(f"{st.session_state.failed_count} photos could not be processed.")
        render_gallery(
            clusters=st.session_state.clusters,
            file_handler=st.session_state.file_handler,
            unidentified_filenames=st.session_state.no_face_filenames,
            unclustered_embeddings=st.session_state.unclustered_embeddings
        )


def process_photos(uploaded_files):
    """Execute processing workflow with parallel preprocessing."""
    st.info("🚀 Processing photos... please wait.")
    
    file_handler = st.session_state.file_handler
    
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    try:
        # 1. Extract
        status_text.text("Extracting images...")
        image_files = file_handler.extract_images_from_uploads(uploaded_files)
        
        if not image_files:
            st.session_state.upload_id = None
            st.error("No valid images found.")
            return

        # 2. Initialize AI models
        status_text.text("Initializing AI models...")
        detector = FaceDetector(thumbnail_dir=file_handler.temp_dir)
        clusterer = FaceClusterer()
        total = len(image_files)

        def progress(done):
            progress_bar.progress(done / total)
            status_text.text(f"Processed {done}/{total} photos")

        start = time.perf_counter()
        batch = process_batches(image_files, detector, progress)
        preprocessing_time = time.perf_counter() - start
        detection_total_time = batch.detection_seconds
        all_embeddings = batch.embeddings
        no_face_images = batch.no_face
        failed_count = len(batch.failed)
        if failed_count == total:
            raise ValueError("No images could be processed")
        st.session_state.failed_count = failed_count

        # 3. Cluster
        status_text.text("Grouping faces...")
        clustering_start = time.time()
        clusters, unclustered_embeddings = clusterer.cluster(all_embeddings)
        clustering_time = time.time() - clustering_start
        
        # Merge unclustered faces with no-face images for the "Unidentified" bucket
        unclustered_filenames = list(set([fe.filename for fe in unclustered_embeddings]))
        final_unidentified_filenames = list(set(no_face_images + unclustered_filenames))
        
        # ========== PERFORMANCE CALCULATIONS ==========
        total_time = preprocessing_time + clustering_time
        decode_time = preprocessing_time - detection_total_time
        throughput = total / total_time if total_time > 0 else 0
        
        # 4. Save State
        st.session_state.clusters = clusters
        st.session_state.no_face_filenames = final_unidentified_filenames
        st.session_state.unclustered_embeddings = unclustered_embeddings
        st.session_state.processed = True
        
        # ========== PERFORMANCE SUMMARY ==========
        print("\n" + "="*60)
        print("📈 PERFORMANCE REPORT")
        print("="*60)
        print(f"Total Images: {total}")
        print(f"Successfully Processed: {total - failed_count}")
        print(f"Failed to Process: {failed_count}")
        print(f"Total Faces Detected: {len(all_embeddings)}")
        print(f"Person Clusters: {len(clusters)}")
        print(f"\n⏱️  TIMING BREAKDOWN:")
        
        # Safe division with zero checks
        decode_speed = total / decode_time if decode_time > 0 else 0
        detect_speed = total / detection_total_time if detection_total_time > 0 else 0
        
        print(f"  Decode + Resize:  {decode_time:.2f}s ({decode_time/total_time*100:.1f}%) - {decode_speed:.1f} img/s")
        print(f"  Face Detection:   {detection_total_time:.2f}s ({detection_total_time/total_time*100:.1f}%) - {detect_speed:.1f} img/s")
        print(f"  Clustering:       {clustering_time:.2f}s ({clustering_time/total_time*100:.1f}%)")
        print(f"  TOTAL:            {total_time:.2f}s")
        print(f"\n🚀 THROUGHPUT: {throughput:.2f} images/second")
        
        if throughput > 0:
            print(f"📊 Est. time for 1000 images: {1000/throughput:.1f}s")
        print("="*60 + "\n")
        
        st.rerun()

    except Exception:
        file_handler.cleanup()
        st.session_state.upload_id = None
        st.error("Processing failed. Please check your images and retry.")


if __name__ == "__main__":
    main()
