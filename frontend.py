import requests
import streamlit as st


API_URL = "http://127.0.0.1:8000/predict"

DEFAULT_ORIGINAL = (
    "Artificial intelligence is transforming education by helping teachers "
    "personalize lessons, automate repetitive tasks, and identify students "
    "who may need additional support. When used thoughtfully, it can improve "
    "access to learning while preserving the teacher's central role."
)

DEFAULT_SUSPECTED = (
    "AI is changing education because it allows instructors to tailor lessons, "
    "reduce routine work, and spot learners who need extra help. If applied "
    "carefully, these tools can expand access to learning without replacing "
    "the importance of teachers."
)


st.set_page_config(
    page_title="Plagiarism Detector",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed",
)


if "text1" not in st.session_state:
    st.session_state.text1 = ""
if "text2" not in st.session_state:
    st.session_state.text2 = ""


def load_example() -> None:
    st.session_state.text1 = DEFAULT_ORIGINAL
    st.session_state.text2 = DEFAULT_SUSPECTED


def reset_inputs() -> None:
    st.session_state.text1 = ""
    st.session_state.text2 = ""


def get_risk_band(score: float) -> tuple[str, str]:
    if score >= 0.85:
        return "High overlap", "#ff6b57"
    if score >= 0.65:
        return "Moderate overlap", "#ffb347"
    return "Low overlap", "#3ddc97"


st.markdown(
    """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;700&family=DM+Sans:wght@400;500;700&display=swap');

        :root {
            --bg: #eef7f5;
            --surface: rgba(255, 255, 255, 0.78);
            --surface-strong: rgba(255, 255, 255, 0.94);
            --text: #13252d;
            --muted: #5a7680;
            --line: rgba(19, 37, 45, 0.12);
            --accent: #169c89;
            --accent-deep: #0d5f66;
            --accent-soft: #dbf5f1;
            --sage: #9ad7cc;
            --gold: #8bc9e8;
        }

        .stApp {
            background:
                radial-gradient(circle at top left, rgba(139, 201, 232, 0.28), transparent 28%),
                radial-gradient(circle at top right, rgba(154, 215, 204, 0.28), transparent 24%),
                linear-gradient(180deg, #f7fcfb 0%, #edf8f6 48%, #e5f2f1 100%);
            color: var(--text);
            font-family: 'DM Sans', sans-serif;
        }

        [data-testid="stHeader"] {
            background: rgba(248, 244, 239, 0.0);
        }

        [data-testid="stToolbar"] {
            right: 1rem;
            top: 0.75rem;
        }

        [data-testid="stToolbar"] button,
        [data-testid="baseButton-headerNoPadding"],
        [data-testid="stMainMenu"] {
            background: rgba(255, 255, 255, 0.82) !important;
            color: var(--text) !important;
            border: 1px solid var(--line) !important;
            border-radius: 999px !important;
            box-shadow: 0 10px 30px rgba(13, 95, 102, 0.10);
        }

        [data-testid="stDecoration"] {
            display: none;
        }

        [data-testid="stSidebar"],
        [data-testid="stSidebarNav"],
        [data-testid="stSidebarCollapsedControl"] {
            display: none !important;
        }

        #MainMenu,
        footer,
        header::before {
            visibility: hidden;
        }

        .block-container {
            padding-top: 2.2rem;
            padding-bottom: 2rem;
        }

        h1, h2, h3, h4 {
            font-family: 'Space Grotesk', sans-serif;
            color: var(--text);
            letter-spacing: -0.03em;
        }

        .hero-card,
        .glass-card,
        .result-card,
        .match-card {
            border: 1px solid var(--line);
            background: var(--surface);
            backdrop-filter: blur(14px);
            border-radius: 24px;
            box-shadow: 0 24px 80px rgba(13, 95, 102, 0.10);
        }

        .hero-card {
            padding: 2rem;
            min-height: 100%;
        }

        .eyebrow {
            display: inline-block;
            padding: 0.35rem 0.7rem;
            border-radius: 999px;
            background: rgba(22, 156, 137, 0.14);
            color: var(--accent-deep);
            font-size: 0.8rem;
            font-weight: 700;
            letter-spacing: 0.06em;
            text-transform: uppercase;
        }

        .hero-title {
            margin: 1rem 0 0.8rem;
            font-size: clamp(2.4rem, 4vw, 4.4rem);
            line-height: 0.95;
        }

        .hero-copy,
        .section-copy,
        .mini-copy {
            color: var(--muted);
            line-height: 1.7;
            font-size: 1rem;
        }

        .hero-stats {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 0.8rem;
            margin-top: 1.5rem;
        }

        .hero-stat {
            background: rgba(255, 255, 255, 0.75);
            border: 1px solid rgba(19, 37, 45, 0.08);
            border-radius: 18px;
            padding: 1rem;
        }

        .hero-stat strong {
            display: block;
            font-family: 'Space Grotesk', sans-serif;
            font-size: 1.4rem;
            margin-bottom: 0.3rem;
        }

        .feature-grid {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 1rem;
            margin-top: 1rem;
        }

        .glass-card,
        .result-card,
        .match-card {
            padding: 1.25rem;
        }

        .feature-title,
        .result-title {
            font-family: 'Space Grotesk', sans-serif;
            font-size: 1.05rem;
            margin-bottom: 0.4rem;
        }

        .result-value {
            font-family: 'Space Grotesk', sans-serif;
            font-size: 2.4rem;
            line-height: 1;
            margin: 0.55rem 0;
        }

        .risk-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            padding: 0.35rem 0.8rem;
            border-radius: 999px;
            font-weight: 700;
            font-size: 0.86rem;
            color: white;
        }

        .section-heading {
            margin-top: 2rem;
            margin-bottom: 0.2rem;
            font-size: 1.7rem;
        }

        .match-card {
            background: var(--surface-strong);
            margin-bottom: 0.9rem;
        }

        .match-label {
            font-size: 0.78rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: var(--accent-deep);
            margin-bottom: 0.35rem;
        }

        .match-text {
            color: var(--text);
            line-height: 1.65;
            margin-bottom: 0.8rem;
        }

        .stTextArea textarea {
            border-radius: 18px;
            border: 1px solid rgba(19, 37, 45, 0.12);
            background: rgba(255, 255, 255, 0.88);
            color: #000000 !important;
            -webkit-text-fill-color: #000000 !important;
            font-size: 1rem;
            line-height: 1.6;
        }

        .stTextArea textarea::placeholder {
            color: rgba(0, 0, 0, 0.62) !important;
            -webkit-text-fill-color: rgba(0, 0, 0, 0.62) !important;
        }

        .stButton > button {
            border-radius: 999px;
            border: none;
            background: linear-gradient(135deg, var(--accent) 0%, #49b8c6 100%);
            color: white;
            font-weight: 700;
            padding: 0.7rem 1.3rem;
            box-shadow: 0 14px 34px rgba(22, 156, 137, 0.24);
        }

        .stButton > button:hover {
            filter: brightness(1.02);
        }

        @media (max-width: 900px) {
            .hero-stats,
            .feature-grid {
                grid-template-columns: 1fr;
            }
        }
    </style>
    """,
    unsafe_allow_html=True,
)

hero_col, panel_col = st.columns([1.5, 1], gap="large")

with hero_col:
    st.markdown(
        """
        <div class="hero-card">
            <span class="eyebrow">Semantic Review Workspace</span>
            <h1 class="hero-title">Detect paraphrase plagiarism with a cleaner, faster review flow.</h1>
            <p class="hero-copy">
                This interface is designed for educators, evaluators, and NLP demos that
                need more than a plain form. Compare source and suspected passages, surface
                high-similarity phrasing, and review matched sentences in one place.
            </p>
            <div class="hero-stats">
                <div class="hero-stat">
                    <strong>FastAPI</strong>
                    <span class="mini-copy">Connected to your existing prediction endpoint.</span>
                </div>
                <div class="hero-stat">
                    <strong>Sentence Match</strong>
                    <span class="mini-copy">Highlights the strongest semantic overlaps.</span>
                </div>
                <div class="hero-stat">
                    <strong>Review Ready</strong>
                    <span class="mini-copy">Built for classroom demos and manual inspection.</span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with panel_col:
    st.markdown(
        """
        <div class="glass-card">
            <div class="feature-title">How the detector works</div>
            <p class="section-copy">
                The model compares sentence embeddings, averages the strongest alignments,
                and returns a normalized score plus candidate sentence matches.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="feature-grid">
            <div class="glass-card">
                <div class="feature-title">Use Case</div>
                <p class="mini-copy">Paraphrased assignments, rewritten summaries, and suspicious overlaps.</p>
            </div>
            <div class="glass-card">
                <div class="feature-title">Decision</div>
                <p class="mini-copy">Compares the score against the configured backend threshold.</p>
            </div>
            <div class="glass-card">
                <div class="feature-title">Output</div>
                <p class="mini-copy">Returns a verdict and matched sentence pairs for inspection.</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


st.markdown('<h2 class="section-heading">Compare Documents</h2>', unsafe_allow_html=True)
st.markdown(
    '<p class="section-copy">Use your own text or load the built-in example to preview the full experience.</p>',
    unsafe_allow_html=True,
)

action_col1, action_col2, action_col3 = st.columns([0.18, 0.15, 0.67])
with action_col1:
    st.button("Load Example", on_click=load_example, use_container_width=True)
with action_col2:
    st.button("Clear", on_click=reset_inputs, use_container_width=True)

input_col1, input_col2 = st.columns(2, gap="large")
with input_col1:
    st.text_area(
        "Original Text",
        key="text1",
        height=280,
        placeholder="Paste the original or reference document excerpt here.",
    )

with input_col2:
    st.text_area(
        "Suspected Text",
        key="text2",
        height=280,
        placeholder="Paste the submission or suspicious paraphrased text here.",
    )


check_clicked = st.button("Analyze Similarity", use_container_width=False)

if check_clicked:
    if not st.session_state.text1.strip() or not st.session_state.text2.strip():
        st.warning("Please enter text in both fields before running the comparison.")
    else:
        with st.spinner("Analyzing semantic similarity..."):
            try:
                response = requests.post(
                    API_URL,
                    json={
                        "text1": st.session_state.text1,
                        "text2": st.session_state.text2,
                    },
                    timeout=30,
                )
                response.raise_for_status()
                result = response.json()
            except requests.exceptions.RequestException:
                st.error(
                    "Could not connect to the API. Start the FastAPI server and try again."
                )
            else:
                similarity = float(result.get("similarity", 0))
                threshold = float(result.get("threshold", 0))
                plagiarized = bool(result.get("plagiarized", False))
                matched_sentences = result.get("matched_sentences", [])
                band_label, band_color = get_risk_band(similarity)

                st.markdown(
                    '<h2 class="section-heading">Analysis Summary</h2>',
                    unsafe_allow_html=True,
                )

                result_col1, result_col2, result_col3 = st.columns(3, gap="large")
                with result_col1:
                    st.markdown(
                        f"""
                        <div class="result-card">
                            <div class="result-title">Similarity Score</div>
                            <div class="result-value">{similarity:.1%}</div>
                            <div class="mini-copy">Normalized semantic overlap between both passages.</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                with result_col2:
                    verdict = "Plagiarism Detected" if plagiarized else "No Plagiarism"
                    st.markdown(
                        f"""
                        <div class="result-card">
                            <div class="result-title">Decision</div>
                            <div class="result-value" style="font-size:1.8rem;">{verdict}</div>
                            <div class="mini-copy">Threshold used by API: {threshold:.1%}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                with result_col3:
                    st.markdown(
                        f"""
                        <div class="result-card">
                            <div class="result-title">Risk Band</div>
                            <div style="margin: 0.75rem 0;">
                                <span class="risk-pill" style="background:{band_color};">{band_label}</span>
                            </div>
                            <div class="mini-copy">Use sentence matches below to validate the model output.</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                if plagiarized:
                    st.error(
                        "The similarity score crossed the configured threshold, so this pair is flagged for review."
                    )
                else:
                    st.success(
                        "The similarity score stayed below the configured threshold."
                    )

                st.markdown(
                    '<h2 class="section-heading">Matched Sentences</h2>',
                    unsafe_allow_html=True,
                )
                if matched_sentences:
                    for match in matched_sentences:
                        st.markdown(
                            f"""
                            <div class="match-card">
                                <div class="match-label">Original Sentence</div>
                                <div class="match-text">{match["text1_sentence"]}</div>
                                <div class="match-label">Suspected Sentence</div>
                                <div class="match-text">{match["text2_sentence"]}</div>
                                <div class="match-label">Pair Similarity</div>
                                <div class="match-text"><strong>{float(match["similarity"]):.1%}</strong></div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                else:
                    st.info(
                        "No sentence pairs crossed the highlight threshold, so there are no detailed matches to display."
                    )
