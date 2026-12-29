"""Page 1: Modern SaaS Homepage + Live Data Snapshot (`ui/pages/dashboard.py`)."""

import html
import pandas as pd
import plotly.express as px
import streamlit as st

from src.evaluation import FIBONACCI_SCALE
from ui.components import ICONS, PLOTLY_CONFIG, badge_html, style_plotly
from ui.storage import load_predictions_df


def _complexity_bucket(val: int) -> str:
    if val <= 2:
        return "Low"
    if val == 3:
        return "Medium"
    return "High"


def render(metadata: dict, reports: dict, model_metrics: dict | None, dark_mode: bool) -> None:
    live_df = load_predictions_df()
    hist_df = reports.get("dataset")
    has_live = not live_df.empty

    # Extract real verified metrics
    stories_count = int(metadata.get("training_rows", 134))
    r2_txt, mae_txt = "—", "—"
    if model_metrics and model_metrics.get("models"):
        ens = next((m for m in model_metrics["models"] if m["name"] == "Voting Ensemble"), model_metrics["models"][0])
        r2_txt = f"{ens['r2']:.3f}"
        mae_txt = f"{ens['mae']:.3f} SP"

    # === 1. MODERN CENTERED SAAS HERO ===
    st.markdown(
        f"""
        <section class="lp-hero">
            <div class="lp-eyebrow">
                <span class="site-live-dot"></span>
                <span>Ensemble ML · Alsaadi &amp; Saeedi (2024)</span>
            </div>
            <h1 class="lp-headline">Estimate Agile user stories with <span>machine-learning clarity</span>.</h1>
            <p class="lp-sub">
                Built for novice Scrum teams. Predict Story Points in seconds, upload full CSV backlogs,
                inspect similar past stories, and track real team velocity — zero guesswork.
            </p>
            <div class="lp-cta-row">
                <a class="lp-btn lp-btn-primary" href="?page=predict" target="_self">Try Effort Estimator →</a>
                <a class="lp-btn lp-btn-ghost" href="?page=batch" target="_self">Batch Estimate CSV</a>
            </div>
        </section>
        """,
        unsafe_allow_html=True,
    )

    # === 2. REAL STATS STRIP ===
    st.markdown(
        f"""
        <div class="lp-stats">
            <div class="lp-stat">
                <div class="lp-stat-val tabular">{stories_count}</div>
                <div class="lp-stat-lbl">Verified User Stories</div>
            </div>
            <div class="lp-stat">
                <div class="lp-stat-val tabular">R² {r2_txt}</div>
                <div class="lp-stat-lbl">10-Fold CV Ensemble Fit</div>
            </div>
            <div class="lp-stat">
                <div class="lp-stat-val tabular">{mae_txt}</div>
                <div class="lp-stat-lbl">Mean Absolute Error</div>
            </div>
            <div class="lp-stat">
                <div class="lp-stat-val tabular">3 → 1</div>
                <div class="lp-stat-lbl">ET · KNN · MLP Voting</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # === 3. BENTO FEATURE SHOWCASE ===
    st.markdown(
        """
        <div class="lp-sec-head">
            <div class="lp-sec-kicker">Everything you need for sprint planning</div>
            <h2 class="lp-sec-title">From raw backlog to confident commitments</h2>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div class="lp-bento">
            <a class="lp-feature" href="?page=predict" target="_self">
                <div class="lp-feat-icon">{ICONS['target']}</div>
                <h3>Single Story Prediction</h3>
                <p>Enter 12 structured effort drivers to get Fibonacci Story Points, estimated hours, and model uncertainty range.</p>
            </a>
            <a class="lp-feature" href="?page=batch" target="_self">
                <div class="lp-feat-icon">{ICONS['layers']}</div>
                <h3>Batch CSV Backlog Estimator <span class="ae-pill pill-indigo" style="margin-left:4px;">New</span></h3>
                <p>Upload a full sprint CSV, estimate every user story instantly, check team capacity, and export results.</p>
            </a>
            <a class="lp-feature" href="?page=predict" target="_self">
                <div class="lp-feat-icon">{ICONS['users']}</div>
                <h3>Similar Historical Stories</h3>
                <p>See the top-5 closest real stories from the dataset right beside every prediction to back up sprint discussions.</p>
            </a>
            <a class="lp-feature" href="?page=history" target="_self">
                <div class="lp-feat-icon">{ICONS['activity']}</div>
                <h3>Persistent SQLite Feedback Loop</h3>
                <p>Save predictions, log actual Story Points after each sprint, filter history, and track real team MAE.</p>
            </a>
            <a class="lp-feature" href="?page=models" target="_self">
                <div class="lp-feat-icon">{ICONS['cpu']}</div>
                <h3>Equal vs. Weighted Ensembles</h3>
                <p>Transparent 10-fold CV metrics across Extra Trees, KNN, MLP, and leak-free adaptive weighted voting.</p>
            </a>
            <a class="lp-feature" href="?page=analytics" target="_self">
                <div class="lp-feat-icon">{ICONS['file']}</div>
                <h3>Exportable Reports &amp; Charts</h3>
                <p>Download print-ready HTML/PDF reports, Markdown summaries, CSV backups, and inspect interactive analytics.</p>
            </a>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # === 4. HOW IT WORKS (3 STEPS) ===
    st.markdown(
        """
        <div class="lp-sec-head">
            <div class="lp-sec-kicker">How it works</div>
            <h2 class="lp-sec-title">Three steps to better sprint estimates</h2>
        </div>
        <div class="lp-steps">
            <div class="lp-step">
                <span class="lp-step-num">01</span>
                <h4>Describe or upload stories</h4>
                <p>Fill in the 12 effort drivers or upload a CSV backlog straight from your sprint sheet.</p>
            </div>
            <div class="lp-step">
                <span class="lp-step-num">02</span>
                <h4>Leak-free ensemble voting</h4>
                <p>Mutual Information picks the top-5 drivers, scales inputs, and averages Extra Trees, KNN, and MLP.</p>
            </div>
            <div class="lp-step">
                <span class="lp-step-num">03</span>
                <h4>Plan, track &amp; improve</h4>
                <p>Commit within sprint capacity, export your report, and log actual Story Points after delivery.</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # === 5. LIVE DATA SNAPSHOT ===
    st.markdown(
        f"""
        <div class="lp-sec-head" style="margin-bottom:10px;">
            <div class="lp-sec-kicker">{"Live workspace activity" if has_live else "Dataset snapshot"}</div>
            <h2 class="lp-sec-title">{"Your recent team estimates" if has_live else "Real historical effort distribution"}</h2>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c_l, c_r = st.columns([1.05, 1.35])
    with c_l:
        with st.container(border=True):
            source = live_df["fibonacci_sp"] if has_live else (hist_df["effort"] if hist_df is not None else None)
            if source is not None:
                counts = source.value_counts().reindex(FIBONACCI_SCALE, fill_value=0)
                ddf = pd.DataFrame({"SP": [str(x) for x in counts.index], "Count": counts.values})
                fig = px.bar(
                    ddf, x="SP", y="Count", text="Count",
                    title="Story Points Distribution",
                    color_discrete_sequence=["#4F46E5"],
                )
                fig.update_traces(textposition="outside", marker_line_width=0)
                st.plotly_chart(style_plotly(fig, 270, dark_mode), width="stretch", config=PLOTLY_CONFIG)

    with c_r:
        with st.container(border=True):
            if has_live:
                rows_html = "".join(
                    f"<tr><td class='tabular'><strong>{html.escape(str(r.prediction_code))}</strong></td>"
                    f"<td>{html.escape(str(r.story_summary)[:32])}</td>"
                    f"<td>{badge_html(str(r.complexity_label), str(r.complexity_label))}</td>"
                    f"<td class='tabular'>{int(r.fibonacci_sp)} SP</td></tr>"
                    for r in live_df.head(5).itertuples()
                )
                st.markdown(
                    "<table class='ae-table'><thead><tr><th>ID</th><th>Story</th><th>Complexity</th><th>Est. SP</th></tr></thead>"
                    f"<tbody>{rows_html}</tbody></table>",
                    unsafe_allow_html=True,
                )
            elif hist_df is not None:
                rows_html = "".join(
                    f"<tr><td class='tabular'><strong>DS-{i + 1:03d}</strong></td>"
                    f"<td>{html.escape(str(r.platform))} · {html.escape(str(r.PL))}</td>"
                    f"<td>{badge_html(_complexity_bucket(int(r.Complexity)), _complexity_bucket(int(r.Complexity)))}</td>"
                    f"<td class='tabular'>{int(r.effort)} SP</td></tr>"
                    for i, r in enumerate(hist_df.head(5).itertuples())
                )
                st.markdown(
                    "<table class='ae-table'><thead><tr><th>ID</th><th>Historical Story</th><th>Complexity</th><th>Actual SP</th></tr></thead>"
                    f"<tbody>{rows_html}</tbody></table>"
                    "<div style='font-size:0.72rem;color:var(--text-3);margin-top:8px;'>"
                    "Showing real reference records until you save a live prediction.</div>",
                    unsafe_allow_html=True,
                )

    # === 6. CLEAN FOOTER ===
    st.markdown(
        """
        <footer class="lp-footer">
            <span><strong>AgileEffort AI</strong> · B.Tech Final-Year Capstone Project</span>
            <span>Paper DOI: <code>10.1016/j.infsof.2024.107447</code> · Dataset DOI: <code>10.17632/v42jh4nfzh.1</code></span>
        </footer>
        """,
        unsafe_allow_html=True,
    )
