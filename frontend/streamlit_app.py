from pathlib import Path
import os
import zipfile

import pandas as pd
import streamlit as st
from PIL import Image

from rice_classification.core.concepts import load_concepts
from rice_classification.core.runtime import resolve_device
from rice_classification.services.act_upload_service import (
    collect_weak_labels_and_embeddings,
    predict_with_act_ensemble,
    train_act_with_weak_labels,
)
from rice_classification.services.concept_generation_service import generate_and_save_concepts
from rice_classification.services.inference_service import load_ensemble_models, predict_image
from rice_classification.services.zero_shot_service import (
    build_text_weight,
    load_clip_model,
)

try:
    from frontend.ui_components import hero_header, illustration_strip, inject_styles
except ModuleNotFoundError:
    # Support direct execution: streamlit run frontend/streamlit_app.py
    from ui_components import hero_header, illustration_strip, inject_styles


def init_state():
    if "clip_loaded" not in st.session_state:
        st.session_state.clip_loaded = False
        st.session_state.clip_model = None
        st.session_state.clip_processor = None
        st.session_state.device = None
        st.session_state.clip_model_name = "openai/clip-vit-base-patch32"

        st.session_state.tech_mode = False
        st.session_state.inference_mode = "train_from_upload"
        st.session_state.act_model_dir = "."

        st.session_state.concepts_path = "configs/concepts.json"
        st.session_state.gemini_api_key = os.getenv("GEMINI_API_KEY", "")
        st.session_state.gemini_model = "gemini-1.5-flash"
        st.session_state.labels_text = "Arborio\nBasmati\nIpsala\nJasmine\nKaracadag"
        st.session_state.concepts_ready = Path(st.session_state.concepts_path).exists()
        st.session_state.text_weight = None
        st.session_state.last_concepts_signature = None
        st.session_state.last_text_weight_signature = None

        st.session_state.pretrained_loaded = False
        st.session_state.pretrained_model1 = None
        st.session_state.pretrained_model2 = None

        st.session_state.latest_rows = None
        st.session_state.latest_images = None
        st.session_state.latest_run_signature = None
        st.session_state.stop_requested = False
        st.session_state.is_running = False


def setup_page():
    st.set_page_config(page_title="Rice Classifier Pro", page_icon=":rice:", layout="wide")
    css = Path("frontend/styles.css").read_text(encoding="utf-8")
    inject_styles(css)
    hero_header()
    illustration_strip()


def render_sidebar():
    st.sidebar.header("Control Panel")
    st.sidebar.caption("Simple interface for end users.")

    if st.session_state.inference_mode == "use_pretrained_pth":
        status = "Ready" if st.session_state.pretrained_loaded else "Waiting to load ACT .pth"
    else:
        status = "Ready" if st.session_state.clip_loaded else "Waiting to load CLIP"
    st.sidebar.caption(f"Status: {status}")

    st.sidebar.divider()
    st.session_state.tech_mode = st.sidebar.toggle(
        "Technical mode",
        value=st.session_state.tech_mode,
        help="Enable to configure model, concepts, and Gemini settings.",
    )
    if st.session_state.tech_mode:
        render_technical_panel()


def render_labels_input():
    st.markdown('<div class="surface-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Labels</div>', unsafe_allow_html=True)
    st.caption("Enter one label per line. The app auto-generates concepts.")
    st.session_state.labels_text = st.text_area(
        "Label list (one per line)",
        value=st.session_state.labels_text,
        height=150,
    )
    st.markdown("</div>", unsafe_allow_html=True)


def ensure_clip_loaded():
    if st.session_state.clip_loaded:
        return True
    try:
        device = resolve_device()
        clip_model, clip_processor = load_clip_model(st.session_state.clip_model_name, device)
        st.session_state.clip_model = clip_model
        st.session_state.clip_processor = clip_processor
        st.session_state.device = device
        st.session_state.clip_loaded = True
        return True
    except Exception as exc:
        st.session_state.clip_loaded = False
        st.error(f"Unable to load CLIP model: {exc}")
        return False


def ensure_concepts_generated():
    labels = [line.strip() for line in st.session_state.labels_text.splitlines() if line.strip()]
    if not labels:
        st.error("Please enter at least one label.")
        return False

    signature = "|".join(labels)
    concepts_path = Path(st.session_state.concepts_path)

    if st.session_state.get("last_concepts_signature") == signature and concepts_path.exists():
        st.session_state.concepts_ready = True
        return True

    if concepts_path.exists():
        try:
            existing = load_concepts(concepts_path)
            if all(label in existing for label in labels):
                st.session_state.last_concepts_signature = signature
                st.session_state.concepts_ready = True
                return True
        except Exception:
            pass

    if not st.session_state.gemini_api_key.strip():
        if concepts_path.exists():
            st.warning("No API key found. Falling back to saved concepts JSON.")
            st.session_state.concepts_ready = True
            return True
        st.error("Gemini API key is missing and no fallback concepts JSON is available.")
        return False

    try:
        generate_and_save_concepts(
            labels,
            st.session_state.gemini_api_key,
            st.session_state.concepts_path,
            model_name=st.session_state.gemini_model,
        )
        st.session_state.last_concepts_signature = signature
        st.session_state.concepts_ready = True
        return True
    except Exception as exc:
        if concepts_path.exists():
            st.warning(f"LLM call failed ({exc}). Falling back to saved concepts JSON.")
            st.session_state.concepts_ready = True
            return True
        st.error(f"Unable to generate concepts and no fallback file is available: {exc}")
        return False


def ensure_pretrained_loaded():
    if st.session_state.pretrained_loaded:
        return True
    try:
        device = resolve_device()
        model1, model2 = load_ensemble_models(st.session_state.act_model_dir, device)
        st.session_state.pretrained_model1 = model1
        st.session_state.pretrained_model2 = model2
        st.session_state.pretrained_loaded = True
        st.session_state.device = device
        return True
    except Exception as exc:
        st.session_state.pretrained_loaded = False
        st.error(f"Unable to load .pth models: {exc}")
        return False


def render_technical_panel():
    with st.sidebar.expander("Model and concepts config", expanded=False):
        st.session_state.inference_mode = st.selectbox(
            "Inference mode",
            options=["train_from_upload", "use_pretrained_pth"],
            format_func=lambda x: (
                "Train ACT from upload" if x == "train_from_upload" else "Use pretrained ACT (.pth)"
            ),
            index=0 if st.session_state.inference_mode == "train_from_upload" else 1,
        )
        st.session_state.clip_model_name = st.text_input("CLIP model", value=st.session_state.clip_model_name)
        st.session_state.act_model_dir = st.text_input(
            "ACT model directory (.pth)",
            value=st.session_state.act_model_dir,
        )
        st.session_state.concepts_path = st.text_input(
            "Concepts JSON path",
            value=st.session_state.concepts_path,
        )
        st.caption("Default: CLIP openai/clip-vit-base-patch32, concepts at configs/concepts.json.")

    with st.sidebar.expander("Gemini concept generator", expanded=False):
        st.session_state.gemini_api_key = st.text_input(
            "Gemini API key",
            value=st.session_state.gemini_api_key,
            type="password",
        )
        st.session_state.gemini_model = st.text_input(
            "Gemini model",
            value=st.session_state.gemini_model,
        )


def render_upload_predictions():
    st.markdown('<div class="surface-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Upload Images</div>', unsafe_allow_html=True)
    uploads = st.file_uploader(
        "Upload one or more images",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True,
        key="multi_upload",
    )
    zip_upload = st.file_uploader(
        "Or upload a ZIP file of images",
        type=["zip"],
        accept_multiple_files=False,
        key="zip_upload",
    )
    st.markdown("</div>", unsafe_allow_html=True)

    prepared_images = []
    if uploads:
        for upload in uploads:
            prepared_images.append((Image.open(upload).convert("RGB"), upload.name))
    elif zip_upload is not None:
        prepared_images = _load_images_from_zip(zip_upload)

    if not prepared_images:
        st.session_state.latest_rows = None
        st.session_state.latest_images = None
        st.session_state.latest_run_signature = None
        return

    labels = [line.strip() for line in st.session_state.labels_text.splitlines() if line.strip()]
    upload_signature = (
        tuple((name, image.size[0], image.size[1]) for image, name in prepared_images),
        tuple(labels),
        st.session_state.inference_mode,
    )
    run_col, stop_col = st.columns(2)
    with run_col:
        trigger_run = st.button("Run labeling and prediction", use_container_width=True)
    with stop_col:
        stop_run = st.button("Stop process", use_container_width=True)

    if stop_run:
        st.session_state.stop_requested = True
        st.session_state.is_running = False
        st.warning("Stop requested. The process will halt at the nearest checkpoint.")
        return

    if trigger_run:
        st.session_state.stop_requested = False
        st.session_state.is_running = True
        if st.session_state.inference_mode == "use_pretrained_pth":
            if not ensure_pretrained_loaded():
                st.session_state.is_running = False
                return
            rows = []
            with st.spinner("Predicting with pretrained ACT ensemble..."):
                for image, name in prepared_images:
                    if st.session_state.stop_requested:
                        st.warning("Process stopped by user.")
                        st.session_state.is_running = False
                        return
                    result = predict_image(
                        image,
                        st.session_state.pretrained_model1,
                        st.session_state.pretrained_model2,
                        st.session_state.device,
                    )
                    rows.append(
                        {
                            "ten_anh": name,
                            "du_doan": result["pred_label"],
                            "do_tin_cay": round(result["confidence"] * 100, 2),
                        }
                    )
        else:
            if not ensure_clip_loaded() or not ensure_concepts_generated():
                st.session_state.is_running = False
                return

            concepts = load_concepts(st.session_state.concepts_path)
            missing = [label for label in labels if label not in concepts]
            if missing:
                st.error(f"Concepts JSON is missing labels: {missing}")
                st.session_state.is_running = False
                return

            signature = "|".join(labels)
            if st.session_state.text_weight is None or st.session_state.get("last_text_weight_signature") != signature:
                st.session_state.text_weight = build_text_weight(
                    st.session_state.clip_model,
                    st.session_state.clip_processor,
                    concepts,
                    labels,
                    "a macro photo of a {} rice grain",
                    st.session_state.device,
                )
                st.session_state.last_text_weight_signature = signature

            only_images = [item[0] for item in prepared_images]
            with st.spinner("Generating CLIP weak labels..."):
                weak_labels, _ = collect_weak_labels_and_embeddings(
                    only_images,
                    st.session_state.clip_model,
                    st.session_state.clip_processor,
                    st.session_state.text_weight,
                    st.session_state.device,
                )
            if st.session_state.stop_requested:
                st.warning("Process stopped by user.")
                st.session_state.is_running = False
                return

            with st.spinner("Running ACT training from weak labels..."):
                act_model1, act_model2 = train_act_with_weak_labels(
                    only_images,
                    weak_labels,
                    num_classes=len(labels),
                    device=st.session_state.device,
                )
            if st.session_state.stop_requested:
                st.warning("Process stopped by user.")
                st.session_state.is_running = False
                return

            with st.spinner("Predicting with ACT ensemble..."):
                rows, _ = predict_with_act_ensemble(
                    prepared_images,
                    act_model1,
                    act_model2,
                    labels,
                    st.session_state.device,
                )
            if st.session_state.stop_requested:
                st.warning("Process stopped by user.")
                st.session_state.is_running = False
                return

        st.session_state.latest_rows = rows
        st.session_state.latest_images = prepared_images
        st.session_state.latest_run_signature = upload_signature
        st.session_state.is_running = False

    if st.session_state.latest_rows is None or st.session_state.latest_run_signature != upload_signature:
        if st.session_state.is_running:
            st.info("Processing...")
        else:
            st.info("Upload images, then click 'Run labeling and prediction'.")
        return

    rows = st.session_state.latest_rows
    prepared_images = st.session_state.latest_images

    st.markdown('<div class="section-title">Results</div>', unsafe_allow_html=True)
    columns = st.columns(3)
    for idx, row in enumerate(rows):
        col = columns[idx % 3]
        with col:
            st.image(prepared_images[idx][0], use_container_width=True)
            st.markdown(f"**Label:** {row['du_doan']}")

    show_technical_details = st.toggle("Show technical details", value=False)
    if show_technical_details:
        table = pd.DataFrame(rows)
        st.markdown("#### Technical details")
        st.dataframe(table, use_container_width=True, hide_index=True)
        summary = (
            table.groupby("du_doan")
            .size()
            .reset_index(name="count")
            .sort_values("count", ascending=False)
        )
        st.bar_chart(summary.set_index("du_doan"))
        st.caption(f"Average confidence: {table['do_tin_cay'].mean():.2f}%")


def _load_images_from_zip(zip_upload):
    image_entries = []
    valid_suffixes = (".jpg", ".jpeg", ".png")
    try:
        with zipfile.ZipFile(zip_upload) as archive:
            for name in archive.namelist():
                if name.lower().endswith(valid_suffixes) and not name.endswith("/"):
                    with archive.open(name) as file:
                        image = Image.open(file).convert("RGB")
                        image_entries.append((image, Path(name).name))
    except Exception as exc:
        st.error(f"Invalid ZIP file: {exc}")
        return []
    if not image_entries:
        st.warning("No supported images found in ZIP.")
    return image_entries


def main():
    init_state()
    setup_page()
    render_sidebar()

    render_labels_input()
    st.divider()
    render_upload_predictions()


if __name__ == "__main__":
    main()
