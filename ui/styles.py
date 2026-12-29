"""
Modern Responsive CSS Design System with Subtle Animations
Palette: Deep Slate (#0F172A) • Royal Blue (#2563EB) • Indigo (#4F46E5) • Emerald (#10B981)
Typography: Inter (with clean system fallback for offline environments)
"""

import streamlit as st


def inject_custom_css() -> None:
    """Apply clean modern SaaS styling, micro-animations, and responsive layout rules."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        @keyframes fadeSlideIn {
            from { opacity: 0; transform: translateY(8px); }
            to   { opacity: 1; transform: translateY(0); }
        }
        @keyframes pulseDot {
            0%, 100% { box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.55); }
            50%      { box-shadow: 0 0 0 6px rgba(16, 185, 129, 0); }
        }
        @keyframes gradientShift {
            0%   { background-position: 0% 50%; }
            50%  { background-position: 100% 50%; }
            100% { background-position: 0% 50%; }
        }

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        }
        .stApp {
            background: #F8FAFC;
        }
        #MainMenu { visibility: hidden; }
        footer { visibility: hidden; }

        .block-container {
            padding-top: 1.65rem;
            padding-bottom: 3rem;
            max-width: 1220px;
            animation: fadeSlideIn 0.38s ease-out;
        }

        /* Sidebar */
        section[data-testid="stSidebar"] {
            background: #0F172A;
            border-right: 1px solid #1E293B;
        }
        section[data-testid="stSidebar"] * {
            color: #E2E8F0;
        }
        section[data-testid="stSidebar"] hr {
            border-color: rgba(148, 163, 184, 0.2);
            margin: 0.9rem 0;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] label {
            border-radius: 10px;
            padding: 0.52rem 0.78rem;
            margin-bottom: 0.2rem;
            transition: background 0.18s ease, transform 0.15s ease;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
            background: rgba(37, 99, 235, 0.16);
            transform: translateX(2px);
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
            background: linear-gradient(90deg, rgba(37,99,235,0.28), rgba(79,70,229,0.18));
            border-left: 3px solid #60A5FA;
        }

        .sb-brand {
            display: flex;
            align-items: center;
            gap: 0.72rem;
            padding-bottom: 0.85rem;
            border-bottom: 1px solid rgba(148, 163, 184, 0.2);
            margin-bottom: 0.8rem;
        }
        .sb-logo {
            width: 40px;
            height: 40px;
            border-radius: 11px;
            background: linear-gradient(135deg, #2563EB, #4F46E5);
            color: #FFFFFF !important;
            display: flex;
            align-items: center;
            justify-content: center;
            font-weight: 800;
            font-size: 1rem;
            box-shadow: 0 6px 14px rgba(37, 99, 235, 0.35);
            flex-shrink: 0;
        }
        .sb-title { font-size: 0.96rem; font-weight: 700; color: #FFFFFF !important; line-height: 1.2; }
        .sb-sub   { font-size: 0.72rem; color: #94A3B8 !important; }
        .live-badge {
            display: inline-flex;
            align-items: center;
            gap: 0.42rem;
            font-size: 0.72rem;
            font-weight: 600;
            color: #6EE7B7 !important;
            margin-top: 0.2rem;
        }
        .live-dot {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background: #10B981;
            animation: pulseDot 2s infinite;
        }
        .sb-card {
            background: rgba(255, 255, 255, 0.05);
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 12px;
            padding: 0.85rem 0.92rem;
            font-size: 0.79rem;
        }
        .sb-label {
            font-size: 0.67rem;
            text-transform: uppercase;
            letter-spacing: 0.07em;
            color: #60A5FA !important;
            font-weight: 700;
            margin-bottom: 0.35rem;
        }
        .sb-chip {
            display: inline-block;
            font-size: 0.68rem;
            font-weight: 600;
            padding: 0.16rem 0.5rem;
            border-radius: 999px;
            margin: 0.18rem 0.16rem 0 0;
            background: rgba(96, 165, 250, 0.14);
            border: 1px solid rgba(96, 165, 250, 0.35);
            color: #DBEAFE !important;
        }

        /* Animated Hero */
        .hero {
            background: linear-gradient(125deg, #0F172A, #1E3A8A, #2563EB, #4F46E5);
            background-size: 240% 240%;
            animation: gradientShift 14s ease infinite;
            border-radius: 20px;
            padding: 2.15rem 2.3rem;
            color: #FFFFFF;
            box-shadow: 0 18px 36px rgba(15, 23, 42, 0.16);
            margin-bottom: 1.4rem;
        }
        .hero-pill {
            display: inline-block;
            padding: 0.24rem 0.75rem;
            border-radius: 999px;
            background: rgba(255, 255, 255, 0.16);
            border: 1px solid rgba(255, 255, 255, 0.28);
            font-size: 0.72rem;
            font-weight: 600;
            letter-spacing: 0.05em;
            text-transform: uppercase;
            color: #E0E7FF;
            margin-bottom: 0.85rem;
        }
        .hero h1 {
            color: #FFFFFF;
            font-size: 2rem;
            font-weight: 800;
            letter-spacing: -0.025em;
            line-height: 1.18;
            margin: 0 0 0.55rem 0;
        }
        .hero p {
            color: #DBEAFE;
            font-size: 1rem;
            line-height: 1.6;
            max-width: 800px;
            margin: 0;
        }

        /* Headers */
        .pg-header {
            margin-bottom: 1.1rem;
            padding-bottom: 0.7rem;
            border-bottom: 1px solid #E2E8F0;
        }
        .pg-title {
            font-size: 1.72rem;
            font-weight: 800;
            color: #0F172A;
            letter-spacing: -0.02em;
            margin: 0;
        }
        .pg-sub {
            font-size: 0.93rem;
            color: #64748B;
            margin: 0.22rem 0 0 0;
        }
        .sec-title {
            display: flex;
            align-items: center;
            gap: 0.5rem;
            font-size: 1.06rem;
            font-weight: 700;
            color: #0F172A;
            margin: 1.15rem 0 0.65rem 0;
        }
        .sec-bar {
            width: 4px;
            height: 18px;
            border-radius: 3px;
            background: linear-gradient(180deg, #2563EB, #4F46E5);
        }

        /* Hover-lift white cards */
        .kpi-card, .feature-card, .wf-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 14px;
            padding: 1.1rem 1.25rem;
            box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
            transition: transform 0.18s ease, box-shadow 0.18s ease, border-color 0.18s ease;
            height: 100%;
        }
        .kpi-card:hover, .feature-card:hover, .wf-card:hover {
            transform: translateY(-2px);
            box-shadow: 0 10px 24px rgba(15, 23, 42, 0.08);
            border-color: #BFDBFE;
        }
        .kpi-accent { border-top: 3px solid #2563EB; }
        .kpi-emerald { border-top: 3px solid #10B981; }
        .kpi-indigo { border-top: 3px solid #4F46E5; }
        .kpi-amber { border-top: 3px solid #D97706; }
        .kpi-label {
            font-size: 0.72rem;
            font-weight: 700;
            color: #64748B;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 0.3rem;
        }
        .kpi-val {
            font-size: 1.6rem;
            font-weight: 800;
            color: #0F172A;
            line-height: 1.15;
        }
        .kpi-sub {
            font-size: 0.79rem;
            color: #475569;
            margin-top: 0.25rem;
        }

        .feature-card h4 {
            margin: 0 0 0.35rem 0;
            font-size: 0.96rem;
            font-weight: 700;
            color: #0F172A;
        }
        .feature-card p {
            margin: 0;
            font-size: 0.85rem;
            color: #64748B;
            line-height: 1.5;
        }

        /* 5-phase responsive workflow */
        .wf-grid {
            display: grid;
            grid-template-columns: repeat(5, minmax(0, 1fr));
            gap: 0.75rem;
        }
        .wf-num {
            width: 28px;
            height: 28px;
            border-radius: 8px;
            background: linear-gradient(135deg, #2563EB, #4F46E5);
            color: #FFFFFF;
            font-size: 0.8rem;
            font-weight: 800;
            display: flex;
            align-items: center;
            justify-content: center;
            margin-bottom: 0.5rem;
        }
        .wf-title { font-size: 0.86rem; font-weight: 700; color: #0F172A; margin-bottom: 0.2rem; }
        .wf-desc  { font-size: 0.77rem; color: #64748B; line-height: 1.45; }

        /* Highlighted prediction result card */
        .result-banner {
            background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 65%, #2563EB 100%);
            border-radius: 18px;
            padding: 1.6rem 1.85rem;
            color: #FFFFFF;
            box-shadow: 0 14px 28px rgba(37, 99, 235, 0.22);
            animation: fadeSlideIn 0.35s ease-out;
            margin: 1rem 0 1.2rem 0;
        }
        .result-kicker {
            font-size: 0.73rem;
            font-weight: 700;
            letter-spacing: 0.07em;
            text-transform: uppercase;
            color: #93C5FD;
            margin-bottom: 0.35rem;
        }
        .result-big {
            font-size: 2.35rem;
            font-weight: 800;
            color: #FFFFFF;
            line-height: 1.15;
            letter-spacing: -0.02em;
        }
        .fib-pill {
            display: inline-block;
            background: #10B981;
            color: #FFFFFF;
            font-size: 0.9rem;
            font-weight: 700;
            padding: 0.28rem 0.82rem;
            border-radius: 999px;
            margin-left: 0.7rem;
            vertical-align: middle;
        }
        .result-meta {
            margin-top: 0.55rem;
            font-size: 0.9rem;
            color: #E0E7FF;
        }
        .status-pill {
            display: inline-block;
            font-size: 0.74rem;
            font-weight: 700;
            padding: 0.16rem 0.62rem;
            border-radius: 999px;
            margin-left: 0.45rem;
        }

        /* Chips */
        .chip-row { display: flex; flex-wrap: wrap; gap: 0.38rem; margin: 0.3rem 0 0.8rem 0; }
        .chip-blue {
            font-size: 0.75rem; font-weight: 600; padding: 0.22rem 0.62rem;
            border-radius: 999px; background: #EFF6FF; color: #1D4ED8; border: 1px solid #BFDBFE;
        }
        .chip-slate {
            font-size: 0.75rem; font-weight: 600; padding: 0.22rem 0.62rem;
            border-radius: 999px; background: #F1F5F9; color: #334155; border: 1px solid #E2E8F0;
        }

        /* Capacity progress bar */
        .cap-track {
            width: 100%;
            height: 12px;
            border-radius: 999px;
            background: #E2E8F0;
            overflow: hidden;
            margin: 0.5rem 0 0.3rem 0;
        }
        .cap-fill {
            height: 100%;
            border-radius: 999px;
            transition: width 0.45s ease;
        }

        /* Soft callout strip */
        .soft-note {
            background: #FFFFFF;
            border-left: 3px solid #2563EB;
            border-top: 1px solid #E2E8F0;
            border-right: 1px solid #E2E8F0;
            border-bottom: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 0.82rem 1rem;
            font-size: 0.84rem;
            color: #334155;
            margin-top: 0.9rem;
        }

        /* Buttons */
        .stButton > button[kind="primary"],
        button[kind="primaryFormSubmit"] {
            background: linear-gradient(135deg, #2563EB, #4F46E5) !important;
            color: #FFFFFF !important;
            border: none !important;
            border-radius: 10px !important;
            font-weight: 600 !important;
            box-shadow: 0 4px 12px rgba(37, 99, 235, 0.25) !important;
            transition: transform 0.14s ease, box-shadow 0.18s ease !important;
        }
        .stButton > button[kind="primary"]:hover,
        button[kind="primaryFormSubmit"]:hover {
            transform: translateY(-1px);
            box-shadow: 0 8px 18px rgba(37, 99, 235, 0.32) !important;
        }
        .stButton > button[kind="secondary"] {
            border-radius: 10px !important;
            font-weight: 600 !important;
            border: 1px solid #CBD5E1 !important;
            transition: border-color 0.15s ease, transform 0.14s ease !important;
        }
        .stButton > button[kind="secondary"]:hover {
            border-color: #2563EB !important;
            transform: translateY(-1px);
        }

        /* Responsive */
        @media (max-width: 900px) {
            .wf-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
        }
        @media (max-width: 640px) {
            .block-container { padding-left: 0.9rem; padding-right: 0.9rem; }
            .hero { padding: 1.45rem 1.25rem; }
            .hero h1 { font-size: 1.45rem; }
            .result-big { font-size: 1.75rem; }
            .fib-pill { margin-left: 0; margin-top: 0.4rem; }
            .wf-grid { grid-template-columns: 1fr; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
