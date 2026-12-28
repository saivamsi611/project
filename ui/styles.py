"""
Minimal CSS Theme (Short, Clean & Easy to Explain in Viva)
Subtle Dark Navy (#0A1F44) + Gold (#C9A227) accents on native Streamlit layout.
"""

import streamlit as st


def inject_custom_css() -> None:
    """Apply minimal spacing and accent polish while keeping native Streamlit clean."""
    st.markdown(
        """
        <style>
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
        .block-container {
            padding-top: 2rem;
            padding-bottom: 2.5rem;
            max-width: 1120px;
        }
        section[data-testid="stSidebar"] {
            border-right: 2px solid #C9A227;
        }
        h1, h2, h3 {
            color: #0A1F44;
        }
        .accent-line {
            height: 3px;
            width: 56px;
            background: #C9A227;
            border-radius: 2px;
            margin: 0.25rem 0 1rem 0;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

