"""Page 6: About Project."""

import streamlit as st
from ui.components import render_five_phase_workflow, render_page_header, render_section_title


def render(metadata: dict) -> None:
    render_page_header(
        "About Project",
        "Project introduction, problem statement, objectives, five-phase methodology, algorithms, and references.",
    )

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown(
            """
            <div class="feature-card" style="margin-bottom:0.9rem;">
                <h4>Project Introduction</h4>
                <p>Accurate software effort estimation helps Agile Scrum teams plan realistic sprints.
                Because work is delivered in user stories, effort is estimated at the
                <strong>user-story level</strong> in Fibonacci Story Points (<code>1–21</code>).</p>
            </div>
            <div class="feature-card">
                <h4>Problem Statement</h4>
                <p>Novice Agile teams lack historical calibration and rely on subjective guesses,
                leading to inconsistent Story Points, misallocated effort, and missed deadlines.
                This app delivers an objective, leak-free ML ensemble baseline.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="feature-card">
                <h4>Objectives &amp; Capabilities</h4>
                <p>
                    1. Follow Alsaadi &amp; Saeedi (2024) methodology &amp; 12 effort drivers.<br><br>
                    2. Audit, clean, and explore the real Mendeley dataset (134 unique rows).<br><br>
                    3. Apply leak-free Mutual Information selection (<code>K = 5</code>) &amp; scaling.<br><br>
                    4. Train <strong>Extra Trees</strong>, <strong>KNN</strong>, <strong>MLP</strong>,
                       plus Equal &amp; Weighted Voting Ensembles.<br><br>
                    5. Provide sprint planning backlog, capacity tracking, similar historical stories,
                       prediction history, and downloadable HTML/Markdown/CSV reports.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    render_section_title("Proposed Methodology — Five-Phase Workflow")
    render_five_phase_workflow()

    render_section_title("Algorithms & Technology Stack")
    a1, a2 = st.columns(2, gap="large")
    with a1:
        st.markdown(
            """
            <div class="feature-card">
                <h4>Machine Learning Algorithms</h4>
                <p>
                    <strong>• Mutual Information:</strong> Non-linear dependency ranking (<code>K = 5</code>).<br><br>
                    <strong>• Extra Trees Regressor:</strong> Randomized tree ensemble.<br><br>
                    <strong>• K-Nearest Neighbors:</strong> Averages 5 closest scaled stories.<br><br>
                    <strong>• Multi-Layer Perceptron:</strong> Neural network (<code>64 → 32</code> hidden units).<br><br>
                    <strong>• Voting Regressor:</strong> Equal-weight &amp; adaptive in-fold weighted ensembles.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with a2:
        st.markdown(
            """
            <div class="feature-card">
                <h4>Technology Stack</h4>
                <div class="chip-row" style="margin-top:0.5rem;">
                    <span class="chip-slate">Python 3.11+</span>
                    <span class="chip-slate">Streamlit</span>
                    <span class="chip-slate">HTML / CSS</span>
                    <span class="chip-slate">Plotly</span>
                    <span class="chip-slate">Pandas</span>
                    <span class="chip-slate">NumPy</span>
                    <span class="chip-slate">Scikit-learn</span>
                    <span class="chip-slate">Matplotlib</span>
                    <span class="chip-slate">Joblib</span>
                </div>
                <p style="margin-top:0.75rem;">
                    Modular architecture keeps ML code in <code>src/</code>, saved artifacts in
                    <code>models/</code>, reports in <code>reports/</code>, and UI pages in <code>ui/</code>.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        f"""
        <div class="soft-note">
            <strong>Primary Paper:</strong> Bashaer Alsaadi &amp; Kawther Saeedi (2024),
            <em>Ensemble Effort Estimation for Novice Agile Teams</em>,
            <em>Information and Software Technology</em>, Vol. 170, 107447.
            DOI: <code>10.1016/j.infsof.2024.107447</code><br>
            <strong>Dataset:</strong> <em>User_stories_dataset (Effort estimation)</em>, Mendeley Data V1.
            DOI: <code>10.17632/v42jh4nfzh.1</code> &nbsp;|&nbsp; Runtime: <code>scikit-learn {metadata['sklearn_version']}</code>
        </div>
        """,
        unsafe_allow_html=True,
    )
