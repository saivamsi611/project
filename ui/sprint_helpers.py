"""
Sprint Planning, History, Similar Stories & Export Helpers
All calculations use the real fitted ML pipeline and genuine cleaned dataset rows.
"""

from datetime import datetime
import html
import numpy as np
import pandas as pd
import streamlit as st

from src.preprocessing import ALL_FEATURES, TARGET_COLUMN


def init_session_state() -> None:
    """Initialize lightweight session-state lists for history and sprint backlog."""
    if "prediction_history" not in st.session_state:
        st.session_state["prediction_history"] = []
    if "sprint_backlog" not in st.session_state:
        st.session_state["sprint_backlog"] = []
    if "sprint_capacity" not in st.session_state:
        st.session_state["sprint_capacity"] = 21


def find_similar_stories(
    pipeline,
    cleaned_df: pd.DataFrame,
    input_row: pd.DataFrame,
    top_n: int = 5,
) -> pd.DataFrame:
    """
    Find the top-N closest genuine historical user stories in the exact
    fitted DriverMISelector (scaled + One-Hot encoded) feature space.
    """
    selector = pipeline.named_steps["selector"]
    X_hist = selector.transform(cleaned_df[ALL_FEATURES])
    X_query = selector.transform(input_row[ALL_FEATURES])

    dists = np.linalg.norm(X_hist - X_query, axis=1)
    top_idx = np.argsort(dists)[:top_n]

    result = cleaned_df.iloc[top_idx].copy().reset_index(drop=True)
    result.insert(0, "Distance", np.round(dists[top_idx], 3))
    # Similarity percentage proxy (1 / (1 + d)) — clean intuitive indicator
    result.insert(1, "Similarity", (100.0 / (1.0 + dists[top_idx])).round(1).astype(str) + "%")

    display_cols = ["Distance", "Similarity"] + [
        c for c in ["Size", "Complexity", "platform", "relatedtechnologies", "PL", "Teammembers", "Experience", TARGET_COLUMN]
        if c in result.columns
    ]
    return result[display_cols].rename(columns={TARGET_COLUMN: "Actual SP"})


def record_prediction_history(
    story_title: str,
    input_dict: dict,
    preds: dict[str, float],
    fib_sp: int,
    spread: float,
) -> dict:
    """Append a prediction entry to session history and return it."""
    entry_id = len(st.session_state["prediction_history"]) + 1
    entry = {
        "ID": f"US-{entry_id:03d}",
        "Timestamp": datetime.now().strftime("%H:%M:%S"),
        "Story": story_title.strip() if story_title.strip() else f"User Story {entry_id}",
        "Ensemble SP": round(max(0.0, preds["Voting Ensemble"]), 2),
        "Fibonacci SP": int(fib_sp),
        "Extra Trees": round(max(0.0, preds["Extra Trees"]), 2),
        "KNN": round(max(0.0, preds["KNN"]), 2),
        "MLP": round(max(0.0, preds["MLP"]), 2),
        "Spread SP": round(spread, 2),
        "Size": int(input_dict["Size"]),
        "Complexity": int(input_dict["Complexity"]),
        "Platform": str(input_dict["platform"]),
        "Tech": str(input_dict["relatedtechnologies"]),
        "Language": str(input_dict["PL"]),
        "Team": int(input_dict["Teammembers"]),
        "Experience (mo)": float(input_dict["Experience"]),
    }
    st.session_state["prediction_history"].append(entry)
    return entry


def add_to_sprint_backlog(entry: dict) -> bool:
    """Add a prediction entry into the sprint backlog (avoids exact ID duplicates)."""
    existing_ids = {item["ID"] for item in st.session_state["sprint_backlog"]}
    if entry["ID"] in existing_ids:
        return False
    backlog_item = {
        "ID": entry["ID"],
        "Story": entry["Story"],
        "Fibonacci SP": entry["Fibonacci SP"],
        "Ensemble SP": entry["Ensemble SP"],
        "Size": entry["Size"],
        "Complexity": entry["Complexity"],
        "Platform": entry["Platform"],
        "Tech": entry["Tech"],
    }
    st.session_state["sprint_backlog"].append(backlog_item)
    return True


def build_prediction_html_report(
    story_title: str,
    input_dict: dict,
    preds: dict[str, float],
    fib_sp: int,
    spread: float,
    guidance: str,
    selected_features: list[str],
    similar_df: pd.DataFrame | None = None,
) -> str:
    """Generate a clean, standalone, print-to-PDF-friendly HTML summary report."""
    safe_title = html.escape(story_title.strip() if story_title.strip() else "Untitled Agile User Story")
    ens_val = max(0.0, preds["Voting Ensemble"])
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M")

    input_rows_html = "".join(
        f"<tr><td><strong>{html.escape(str(k))}</strong></td><td>{html.escape(str(v))}</td></tr>"
        for k, v in input_dict.items()
    )
    similar_html = ""
    if similar_df is not None and not similar_df.empty:
        headers = "".join(f"<th>{html.escape(str(c))}</th>" for c in similar_df.columns)
        body = "".join(
            "<tr>" + "".join(f"<td>{html.escape(str(v))}</td>" for v in row) + "</tr>"
            for row in similar_df.itertuples(index=False, name=None)
        )
        similar_html = f"""
        <h2>Top Similar Historical User Stories</h2>
        <table><thead><tr>{headers}</tr></thead><tbody>{body}</tbody></table>
        """

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Effort Estimation Report - {safe_title}</title>
<style>
  body {{ font-family: Inter, Segoe UI, Arial, sans-serif; color: #0F172A; max-width: 820px; margin: 32px auto; padding: 0 20px; }}
  .hero {{ background: #0F172A; color: #fff; padding: 24px 28px; border-radius: 14px; border-left: 6px solid #2563EB; }}
  .hero h1 {{ margin: 0 0 6px 0; font-size: 22px; }}
  .hero p {{ margin: 0; color: #CBD5E1; font-size: 13px; }}
  .kpi-row {{ display: flex; gap: 14px; margin: 20px 0; }}
  .kpi {{ flex: 1; background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 10px; padding: 14px; }}
  .kpi .lbl {{ font-size: 11px; color: #64748B; text-transform: uppercase; font-weight: 700; }}
  .kpi .val {{ font-size: 22px; font-weight: 800; color: #0F172A; margin-top: 4px; }}
  h2 {{ font-size: 16px; color: #1E3A8A; border-bottom: 2px solid #E2E8F0; padding-bottom: 6px; margin-top: 26px; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 10px; font-size: 13px; }}
  th, td {{ border: 1px solid #E2E8F0; padding: 8px 10px; text-align: left; }}
  th {{ background: #F1F5F9; color: #0F172A; }}
  .foot {{ margin-top: 28px; font-size: 11px; color: #64748B; border-top: 1px solid #E2E8F0; padding-top: 10px; }}
  @media print {{ body {{ margin: 0; }} }}
</style>
</head>
<body>
  <div class="hero">
    <h1>Agile User-Story Effort Estimation Report</h1>
    <p>Story: {safe_title} &nbsp;|&nbsp; Generated: {generated_at}</p>
  </div>
  <div class="kpi-row">
    <div class="kpi"><div class="lbl">Voting Ensemble</div><div class="val">{ens_val:.2f} SP</div></div>
    <div class="kpi"><div class="lbl">Nearest Fibonacci</div><div class="val">{fib_sp} SP</div></div>
    <div class="kpi"><div class="lbl">Model Spread</div><div class="val">{spread:.2f} SP</div></div>
  </div>
  <p><strong>Sprint Planning Guidance:</strong> {html.escape(guidance)}</p>
  <h2>Individual Model Breakdown</h2>
  <table>
    <thead><tr><th>Model</th><th>Predicted Effort (SP)</th></tr></thead>
    <tbody>
      <tr><td>Extra Trees Regressor</td><td>{max(0.0, preds['Extra Trees']):.2f}</td></tr>
      <tr><td>K-Nearest Neighbors (k=5)</td><td>{max(0.0, preds['KNN']):.2f}</td></tr>
      <tr><td>Multi-Layer Perceptron</td><td>{max(0.0, preds['MLP']):.2f}</td></tr>
      <tr><td><strong>Voting Regressor (Ensemble)</strong></td><td><strong>{ens_val:.2f}</strong></td></tr>
    </tbody>
  </table>
  <h2>Input Effort Drivers (12 Features)</h2>
  <p style="font-size:12px;color:#475569;">Active Top-5 MI Drivers: {html.escape(', '.join(selected_features))}</p>
  <table><thead><tr><th>Driver</th><th>Value</th></tr></thead><tbody>{input_rows_html}</tbody></table>
  {similar_html}
  <div class="foot">
    Generated by Ensemble Effort Estimation for Novice Agile Teams (Alsaadi &amp; Saeedi, 2024 methodology).
    Tip: Open this HTML file in any browser and press Ctrl+P → "Save as PDF".
  </div>
</body>
</html>"""


def build_prediction_markdown_report(
    story_title: str,
    input_dict: dict,
    preds: dict[str, float],
    fib_sp: int,
    spread: float,
    guidance: str,
) -> str:
    title = story_title.strip() if story_title.strip() else "Untitled Agile User Story"
    lines = [
        "# Effort Estimation Summary",
        "",
        f"**User Story:** {title}",
        f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "",
        f"- **Voting Ensemble:** `{max(0.0, preds['Voting Ensemble']):.2f} SP`",
        f"- **Nearest Fibonacci:** `{fib_sp} SP`",
        f"- **Model Spread:** `{spread:.2f} SP`",
        f"- **Sprint Guidance:** {guidance}",
        "",
        "## Individual Models",
        f"- Extra Trees: `{max(0.0, preds['Extra Trees']):.2f} SP`",
        f"- KNN (k=5): `{max(0.0, preds['KNN']):.2f} SP`",
        f"- MLP: `{max(0.0, preds['MLP']):.2f} SP`",
        "",
        "## Input Drivers",
    ]
    lines += [f"- **{k}:** `{v}`" for k, v in input_dict.items()]
    return "\n".join(lines)
