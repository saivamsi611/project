"""Page 3: Prediction History (`ui/pages/history.py`) — SQLite + Pagination + @st.dialog."""

import json
import math
import pandas as pd
import streamlit as st

from ui.components import badge_html, render_page_header
from ui.storage import delete_prediction, load_predictions_df, update_actual_effort

PAGE_SIZE = 10


@st.dialog("Prediction Details")
def _view_details_dialog(row: dict) -> None:
    st.markdown(f"**{row['prediction_code']}** · {row['story_summary']}")
    st.caption(f"Saved at `{row['created_at']}` · Model: `{row['model_used']}`")
    c1, c2, c3 = st.columns(3)
    c1.metric("Predicted SP", f"{row['predicted_sp']:.2f}")
    c2.metric("Fibonacci SP", f"{int(row['fibonacci_sp'])}")
    c3.metric("Estimated Hours", f"{row['estimated_hours']:.1f} h")
    st.markdown(
        f"Base estimators — Extra Trees: `{row['et_pred']:.2f}` · "
        f"KNN: `{row['knn_pred']:.2f}` · MLP: `{row['mlp_pred']:.2f}`"
    )
    st.divider()
    st.markdown("**All 12 Input Effort Drivers**")
    inputs = json.loads(row["inputs_json"])
    st.dataframe(pd.DataFrame([inputs]), width="stretch", hide_index=True)
    st.divider()
    # Real-life feedback loop: log actual completed Story Points
    default_actual = float(row["actual_sp"]) if pd.notna(row["actual_sp"]) else float(row["fibonacci_sp"])
    new_actual = st.number_input("Log Actual Story Points (after sprint completion)", min_value=0.0, max_value=100.0, value=default_actual, step=1.0)
    if st.button("Save Actual SP", type="primary", width="stretch"):
        update_actual_effort(int(row["id"]), new_actual)
        st.toast(f"Logged actual effort ({new_actual:.0f} SP) for {row['prediction_code']}", icon="✅")
        st.rerun()


@st.dialog("Confirm Deletion")
def _confirm_delete_dialog(row_id: int, code: str) -> None:
    st.write(f"Are you sure you want to permanently delete prediction **{code}**?")
    st.caption("This action cannot be undone.")
    c1, c2 = st.columns(2)
    if c1.button("Cancel", width="stretch"):
        st.rerun()
    if c2.button("Delete Record", type="primary", width="stretch"):
        delete_prediction(row_id)
        st.toast(f"Deleted {code}", icon="🗑️")
        st.rerun()


def render() -> None:
    render_page_header(
        "Prediction History",
        "Search, filter, inspect, log actual sprint effort, export CSV, or manage saved predictions (persisted in SQLite).",
    )

    df = load_predictions_df()
    if df.empty:
        st.markdown(
            """
            <div class="ae-empty">
              <h3>No saved predictions yet</h3>
              <p>Run an estimate on Effort Prediction and click <strong>Save Prediction</strong> to store it permanently here.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Go to Effort Prediction", type="primary"):
            st.query_params["page"] = "predict"
            st.session_state["nav_page"] = "Effort Prediction"
            st.rerun()
        return

    df["date_only"] = pd.to_datetime(df["created_at"]).dt.date

    # Top filter bar
    f1, f2, f3, f4 = st.columns([2.0, 1.2, 1.4, 1.1], vertical_alignment="bottom")
    with f1:
        query = st.text_input("Search story / ID / platform", placeholder="Search keywords...")
    with f2:
        comp_filter = st.selectbox("Complexity", options=["All", "Low", "Medium", "High"])
    with f3:
        min_d, max_d = df["date_only"].min(), df["date_only"].max()
        date_range = st.date_input("Date range", value=(min_d, max_d))
    with f4:
        st.download_button(
            "Export CSV",
            data=df.drop(columns=["date_only"]).to_csv(index=False).encode("utf-8"),
            file_name="agile_effort_history.csv",
            mime="text/csv",
            width="stretch",
        )

    filtered = df.copy()
    if query.strip():
        q = query.strip().lower()
        mask = (
            filtered["prediction_code"].str.lower().str.contains(q, na=False)
            | filtered["story_summary"].str.lower().str.contains(q, na=False)
            | filtered["platform"].str.lower().str.contains(q, na=False)
        )
        filtered = filtered[mask]
    if comp_filter != "All":
        filtered = filtered[filtered["complexity_label"] == comp_filter]
    if isinstance(date_range, tuple) and len(date_range) == 2:
        filtered = filtered[(filtered["date_only"] >= date_range[0]) & (filtered["date_only"] <= date_range[1])]

    if filtered.empty:
        st.info("No saved predictions match your current filters.")
        return

    # Pagination (10 rows per page)
    total_pages = max(1, math.ceil(len(filtered) / PAGE_SIZE))
    page_num = int(st.session_state.get("history_page", 1))
    page_num = max(1, min(page_num, total_pages))
    start = (page_num - 1) * PAGE_SIZE
    page_df = filtered.iloc[start : start + PAGE_SIZE]

    st.caption(f"Showing **{start + 1}–{min(start + PAGE_SIZE, len(filtered))}** of **{len(filtered)}** saved prediction(s).")

    # Table header
    hdr = st.columns([1.0, 1.4, 2.2, 1.0, 1.1, 1.0, 1.0, 1.4])
    for col, title in zip(hdr, ["ID", "Date", "Story", "Exp.", "Complexity", "Pred. SP", "Effort", "Actions"]):
        col.markdown(f"<span style='font-size:0.72rem;font-weight:700;color:var(--text-muted);text-transform:uppercase;'>{title}</span>", unsafe_allow_html=True)

    for _, r in page_df.iterrows():
        row_dict = r.to_dict()
        cols = st.columns([1.0, 1.4, 2.2, 1.0, 1.1, 1.0, 1.0, 1.4], vertical_alignment="center")
        cols[0].markdown(f"<strong class='tabular'>{r['prediction_code']}</strong>", unsafe_allow_html=True)
        cols[1].caption(str(r["created_at"])[:16])
        cols[2].write(str(r["story_summary"])[:32])
        cols[3].markdown(f"<span class='tabular'>{r['team_experience']:.0f} mo</span>", unsafe_allow_html=True)
        cols[4].markdown(badge_html(str(r["complexity_label"]), str(r["complexity_label"])), unsafe_allow_html=True)
        actual_txt = f" (act: {int(r['actual_sp'])})" if pd.notna(r["actual_sp"]) else ""
        cols[5].markdown(f"<span class='tabular'>{int(r['fibonacci_sp'])} SP{actual_txt}</span>", unsafe_allow_html=True)
        cols[6].markdown(f"<span class='tabular'>{r['estimated_hours']:.1f} h</span>", unsafe_allow_html=True)
        a_col1, a_col2 = cols[7].columns(2)
        if a_col1.button("View", key=f"view_{r['id']}", width="stretch"):
            _view_details_dialog(row_dict)
        if a_col2.button("Del", key=f"del_{r['id']}", width="stretch"):
            _confirm_delete_dialog(int(r["id"]), str(r["prediction_code"]))

    st.write("")
    p_l, p_m, p_r = st.columns([1, 2, 1], vertical_alignment="center")
    if p_l.button("← Previous", disabled=(page_num <= 1), width="stretch"):
        st.session_state["history_page"] = page_num - 1
        st.rerun()
    p_m.markdown(f"<div style='text-align:center;font-size:0.84rem;color:var(--text-secondary);'>Page <strong>{page_num}</strong> of <strong>{total_pages}</strong></div>", unsafe_allow_html=True)
    if p_r.button("Next →", disabled=(page_num >= total_pages), width="stretch"):
        st.session_state["history_page"] = page_num + 1
        st.rerun()
