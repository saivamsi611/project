"""Page 7: Settings (`ui/pages/settings.py`) — Theme, Calibration, Model & Data Management."""

import streamlit as st
from ml.predict import PIPELINE_PATH, retrain_and_save_pipeline
from ui.components import render_page_header
from ui.storage import (
    DB_PATH,
    clear_all_predictions,
    get_setting,
    load_predictions_df,
    set_setting,
)


@st.dialog("Reset Prediction History")
def _confirm_reset_dialog() -> None:
    st.write("This will permanently delete **all saved predictions** from your local SQLite database.")
    st.caption("Download a CSV backup first if you want to keep your records.")
    c1, c2 = st.columns(2)
    if c1.button("Cancel", width="stretch"):
        st.rerun()
    if c2.button("Confirm Reset", type="primary", width="stretch"):
        clear_all_predictions()
        st.session_state.pop("active_prediction", None)
        st.toast("Prediction history cleared.", icon="🗑️")
        st.rerun()


def render(metadata: dict) -> None:
    render_page_header(
        "Settings",
        "Customize appearance, team effort calibration, active ML artifact management, and SQLite data storage.",
    )

    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.markdown("**Appearance & Estimation Defaults**")
            dark_pref = st.toggle("Dark Mode", value=bool(st.session_state.get("dark_mode", False)))
            fib_pref = st.toggle(
                "Round recommended Story Points to Fibonacci scale",
                value=(get_setting("use_fibonacci", "1") == "1"),
            )
            hours_val = st.number_input(
                "Hours per Story Point (team calibration)",
                min_value=1.0,
                max_value=40.0,
                value=float(get_setting("hours_per_sp", "6.0")),
                step=0.5,
                help="Converts predicted Story Points into estimated person-hours.",
            )
            if st.button("Save Preferences", type="primary", width="stretch"):
                st.session_state["dark_mode"] = dark_pref
                set_setting("dark_mode", "1" if dark_pref else "0")
                set_setting("use_fibonacci", "1" if fib_pref else "0")
                set_setting("hours_per_sp", str(hours_val))
                st.toast("Preferences saved!", icon="✅")
                st.rerun()

    with c2:
        with st.container(border=True):
            st.markdown("**Model Management**")
            exists_txt = f"Found ({PIPELINE_PATH.stat().st_size / 1024:.1f} KB)" if PIPELINE_PATH.exists() else "Not found (using auto-rebuild)"
            st.write(f"**Active artifact:** `{PIPELINE_PATH.name}`")
            st.caption(f"Status: {exists_txt} · Loaded via: `{metadata.get('loaded_via', 'joblib')}`")
            st.caption(f"Scikit-learn runtime: `{metadata.get('sklearn_version')}` · Rows: `{metadata.get('training_rows')}`")
            if st.button("Retrain Ensemble Pipeline", width="stretch"):
                with st.spinner("Retraining Extra Trees, KNN, MLP & Voting Regressor..."):
                    try:
                        updated = retrain_and_save_pipeline()
                        st.toast(f"Retrained on {updated['training_rows']} stories!", icon="✅")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Retraining failed: {exc}")

    st.write("")
    with st.container(border=True):
        st.markdown("**Data Management (SQLite Storage)**")
        df = load_predictions_df()
        st.caption(f"Database path: `{DB_PATH}` · Saved predictions: **{len(df)}**")
        d1, d2 = st.columns(2)
        with d1:
            if not df.empty:
                st.download_button(
                    "Export History Backup (CSV)",
                    data=df.to_csv(index=False).encode("utf-8"),
                    file_name="agile_effort_backup.csv",
                    mime="text/csv",
                    width="stretch",
                )
            else:
                st.button("Export History Backup (CSV)", disabled=True, width="stretch")
        with d2:
            if st.button("Reset Prediction History", disabled=df.empty, width="stretch"):
                _confirm_reset_dialog()
