"""Page 3: Sprint Planning Backlog & Prediction History."""

import pandas as pd
import plotly.express as px
import streamlit as st

from ui.components import (
    BLUE,
    EMERALD,
    INDIGO,
    PLOTLY_CONFIG,
    render_capacity_bar,
    render_kpi,
    render_page_header,
    render_section_title,
    style_plotly,
)
from ui.sprint_helpers import add_to_sprint_backlog, init_session_state


def render() -> None:
    init_session_state()
    render_page_header(
        "Sprint Planner & History",
        "Manage your sprint backlog, check team capacity, compare estimated user stories, and export CSV reports.",
    )

    backlog = st.session_state["sprint_backlog"]
    history = st.session_state["prediction_history"]

    tab_sprint, tab_history = st.tabs(
        [f"📋 Sprint Backlog ({len(backlog)})", f"🕒 Prediction History ({len(history)})"]
    )

    with tab_sprint:
        top_l, top_r = st.columns([1.2, 2.2], gap="large")
        with top_l:
            capacity = st.number_input(
                "Sprint Capacity (Story Points)",
                min_value=1,
                max_value=500,
                value=int(st.session_state["sprint_capacity"]),
                step=1,
                help="Total Fibonacci Story Points your Agile team can realistically commit to in this sprint.",
            )
            st.session_state["sprint_capacity"] = int(capacity)

        total_fib = sum(item["Fibonacci SP"] for item in backlog)
        total_cont = sum(item["Ensemble SP"] for item in backlog)

        with top_r:
            render_capacity_bar(total_fib, capacity)

        st.write("")
        k1, k2, k3 = st.columns(3, gap="medium")
        with k1:
            render_kpi("Committed Stories", str(len(backlog)), "In active sprint backlog", "accent")
        with k2:
            render_kpi("Total Fibonacci SP", f"{total_fib} SP", f"Continuous sum: {total_cont:.2f} SP", "indigo")
        with k3:
            remaining = capacity - total_fib
            tone = "emerald" if remaining >= 0 else "amber"
            sub = "Capacity available" if remaining >= 0 else "Exceeds sprint capacity"
            render_kpi("Remaining Buffer", f"{remaining:+d} SP", sub, tone)

        st.write("")
        if not backlog:
            st.info(
                "Your sprint backlog is empty. Go to **Effort Prediction**, estimate a user story, "
                "and click **Add to Sprint Backlog** — or promote saved items from the **Prediction History** tab."
            )
        else:
            backlog_df = pd.DataFrame(backlog)
            render_section_title("Committed User Stories")
            st.dataframe(backlog_df, width="stretch", hide_index=True)

            # Sprint effort breakdown chart
            fig = px.bar(
                backlog_df,
                x="ID",
                y="Fibonacci SP",
                color="Fibonacci SP",
                hover_data=["Story", "Ensemble SP", "Platform", "Tech"],
                text="Fibonacci SP",
                title="Story Points Distribution Across Sprint Backlog",
                color_continuous_scale=[[0, "#93C5FD"], [0.5, BLUE], [1, INDIGO]],
            )
            fig.update_layout(coloraxis_showscale=False, xaxis_title="User Story ID", yaxis_title="Fibonacci SP")
            fig.update_traces(textposition="outside")
            st.plotly_chart(style_plotly(fig, height=340), width="stretch", config=PLOTLY_CONFIG)

            # Controls: remove single item, export CSV, clear all
            b1, b2, b3 = st.columns([1.6, 1.2, 1.0])
            with b1:
                remove_id = st.selectbox(
                    "Remove story",
                    options=[item["ID"] for item in backlog],
                    label_visibility="collapsed",
                )
            with b2:
                if st.button("Remove Selected", width="stretch"):
                    st.session_state["sprint_backlog"] = [
                        item for item in backlog if item["ID"] != remove_id
                    ]
                    st.rerun()
            with b3:
                if st.button("Clear Backlog", width="stretch"):
                    st.session_state["sprint_backlog"] = []
                    st.rerun()

            csv_bytes = backlog_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇️ Download Sprint Backlog (CSV)",
                data=csv_bytes,
                file_name="sprint_backlog.csv",
                mime="text/csv",
                type="primary",
                width="stretch",
            )

    with tab_history:
        if not history:
            st.info(
                "No predictions saved in this session yet. Every story you estimate on **Effort Prediction** "
                "is automatically recorded here so you can compare and export them."
            )
        else:
            hist_df = pd.DataFrame(history)
            render_section_title("Session Prediction History")
            st.dataframe(hist_df, width="stretch", hide_index=True)

            # Side-by-side story comparison chart
            compare_melt = hist_df.melt(
                id_vars=["ID", "Story"],
                value_vars=["Extra Trees", "KNN", "MLP", "Ensemble SP"],
                var_name="Model",
                value_name="Story Points",
            )
            fig_h = px.bar(
                compare_melt,
                x="ID",
                y="Story Points",
                color="Model",
                barmode="group",
                hover_data=["Story"],
                title="Compare Model Estimates Across Your Saved Stories",
                color_discrete_map={
                    "Extra Trees": EMERALD,
                    "KNN": "#3B82F6",
                    "MLP": "#F59E0B",
                    "Ensemble SP": INDIGO,
                },
            )
            st.plotly_chart(style_plotly(fig_h, height=360), width="stretch", config=PLOTLY_CONFIG)

            h1, h2, h3 = st.columns([1.6, 1.2, 1.0])
            with h1:
                pick_id = st.selectbox(
                    "Select story to add to Sprint Backlog",
                    options=[item["ID"] for item in history],
                    label_visibility="collapsed",
                )
            with h2:
                if st.button("Add to Sprint Backlog", type="primary", width="stretch"):
                    target_item = next(item for item in history if item["ID"] == pick_id)
                    if add_to_sprint_backlog(target_item):
                        st.success(f"Added **{pick_id}** to Sprint Backlog!")
                        st.rerun()
                    else:
                        st.warning(f"**{pick_id}** is already in the Sprint Backlog.")
            with h3:
                if st.button("Clear History", width="stretch"):
                    st.session_state["prediction_history"] = []
                    st.rerun()

            st.download_button(
                "⬇️ Download Prediction History (CSV)",
                data=hist_df.to_csv(index=False).encode("utf-8"),
                file_name="prediction_history.csv",
                mime="text/csv",
                width="stretch",
            )
