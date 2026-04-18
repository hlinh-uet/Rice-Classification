import pandas as pd
import streamlit as st


def inject_styles(css_text):
    st.markdown(f"<style>{css_text}</style>", unsafe_allow_html=True)


def hero_header():
    st.markdown(
        """
        <div class="hero-card">
            <div class="status-pill">Welcome!</div>
            <h2 style="margin:0.35rem 0 0 0;">Rice Classification </h2>
            <p style="margin:0.5rem 0 0 0; color: #cbd5e1; font-weight: 300;">State-of-the-art workflow for advanced inference: type labels, batch upload images, and get real-time, highly-accurate predictions.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def illustration_strip():
    st.markdown(
        """
        <div class="illu-grid">
          <div class="illu-card">
            <div class="illu-title">
                <span style="font-size: 1.5rem; display: block; margin-bottom: 0.5rem;">📝</span>
                Label Matrix
            </div>
            <div class="illu-desc">Define semantic classes for zero-shot recognition.</div>
          </div>
          <div class="illu-card">
            <div class="illu-title">
                <span style="font-size: 1.5rem; display: block; margin-bottom: 0.5rem;">🚀</span>
                Batch Processing
            </div>
            <div class="illu-desc">Process high-res images in real-time or ZIP archives.</div>
          </div>
          <div class="illu-card">
            <div class="illu-title">
                <span style="font-size: 1.5rem; display: block; margin-bottom: 0.5rem;">⚡</span>
                Inference Results
            </div>
            <div class="illu-desc">Instant confidence metrics and visual feedback.</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def show_top_probabilities(probabilities):
    table = (
        pd.DataFrame({"Class": list(probabilities.keys()), "Probability": list(probabilities.values())})
        .sort_values("Probability", ascending=False)
        .reset_index(drop=True)
    )
    table["Probability"] = (table["Probability"] * 100).round(2).astype(str) + "%"
    st.dataframe(table, use_container_width=True, hide_index=True)
