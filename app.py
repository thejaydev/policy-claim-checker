"""Streamlit interface for checking an AI answer against a policy."""

from __future__ import annotations

import utils.session
import hashlib
import io
import json
from pathlib import Path

import streamlit as st
from pypdf import PdfReader

from v2.checker import ClaimResult, check_claims, load_nli_model
from v2.retrieval import BM25Index, Passage, chunk_policy_text


st.set_page_config(
    page_title="Policy claim checker",
    page_icon="📄",
    layout="wide",
)

EXAMPLE_CASES_FILE = Path(__file__).parent / "v1" / "examples" / "cases.json"
EXAMPLE_CASE = next(
    case
    for case in json.loads(EXAMPLE_CASES_FILE.read_text(encoding="utf-8"))
    if case["name"] == "mixed answer"
)
POLICY_INDEX_VERSION = "bm25-plural-normalization-v1"


def read_policy_passages(uploaded_file) -> list[Passage]:
    """Extract policy text while retaining file, section, and PDF page labels."""
    extension = Path(uploaded_file.name).suffix.lower()
    content = uploaded_file.getvalue()

    if extension in {".txt", ".md"}:
        try:
            text = content.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValueError(
                "This text file is not UTF-8 encoded. Save it as UTF-8 and upload it again."
            ) from exc
        return chunk_policy_text(text, uploaded_file.name)

    if extension == ".pdf":
        try:
            reader = PdfReader(io.BytesIO(content))
            passages: list[Passage] = []
            for page_number, page in enumerate(reader.pages, start=1):
                passages.extend(
                    chunk_policy_text(
                        page.extract_text() or "",
                        uploaded_file.name,
                        page_number=page_number,
                    )
                )
            return passages
        except Exception as exc:
            raise ValueError(
                "Could not read this PDF. Check that it is a valid, unlocked PDF."
            ) from exc

    raise ValueError("Upload a PDF, TXT, or Markdown policy document.")


@st.cache_resource(show_spinner="Loading the local MiniLM model…")
def cached_nli_model():
    """Load one shared model instance instead of reloading on each rerun."""
    return load_nli_model()


def render_results(results: list[ClaimResult], policy_name: str) -> None:
    """Show verdict tags, possible corrections, and source passages."""
    st.markdown('<div class="results-rule"></div>', unsafe_allow_html=True)
    st.subheader("Review results")
    st.caption(f"Policy checked: {policy_name}")

    if not results:
        st.info("No answer sentences were found. Add an answer and check it again.")
        return

    statuses = ("supported", "contradicted", "unsupported", "needs_review", "not_found")
    counts = {verdict: sum(item.verdict == verdict for item in results) for verdict in statuses}
    st.markdown(
        '<div class="result-summary">'
        f'<strong>{len(results)} claims reviewed</strong>'
        '<div class="result-counts">'
        f'<span class="count supported">{counts["supported"]} supported</span>'
        f'<span class="count contradicted">{counts["contradicted"]} contradicted</span>'
        f'<span class="count unsupported">{counts["unsupported"]} unsupported</span>'
        f'<span class="count needs_review">{counts["needs_review"]} review</span>'
        f'<span class="count not_found">{counts["not_found"]} not found</span>'
        "</div></div>",
        unsafe_allow_html=True,
    )
    st.caption("NLI scores are model confidence estimates and need policy-specific calibration.")

    labels = {
        "supported": "Supported",
        "contradicted": "Contradicted",
        "unsupported": "Unsupported",
        "needs_review": "Needs review",
        "not_found": "Not found",
    }
    for index, result in enumerate(results, start=1):
        with st.container(border=True):
            status, score = st.columns([1, 1])
            with status:
                st.markdown(
                    f'<span class="verdict {result.verdict}">'
                    f'{labels[result.verdict]}</span>',
                    unsafe_allow_html=True,
                )
            with score:
                st.caption(f"NLI score: {result.confidence:.0%}")

            st.markdown(f"**Claim {index}**")
            st.write(result.claim)
            st.caption(result.reason)

            if result.tags:
                tag_labels = ", ".join(tag.replace("_", " ").title() for tag in result.tags)
                st.markdown(f"**Tags:** {tag_labels}")
            if result.suggested_correction:
                st.info(result.suggested_correction)

            if result.evidence:
                with st.expander("Policy evidence"):
                    for evidence in result.evidence:
                        st.caption(
                            f"{evidence.location} | "
                            f"entails {evidence.entailment:.0%}, "
                            f"contradicts {evidence.contradiction:.0%}, "
                            f"neutral {evidence.neutral:.0%}"
                        )
                        st.text(evidence.text)
            else:
                st.caption("No matching policy passage was found.")


st.markdown(
    """<style>
    :root {
        --ink: #1d3040;
        --muted: #5a6c7b;
        --paper: #ffffff;
        --canvas: #edf2f6;
        --line: #d6e0e8;
        --blue: #245d8d;
        --blue-deep: #17476f;
        --green: #23644f;
        --green-wash: #e7f2ec;
        --amber: #815a17;
        --amber-wash: #f7f0df;
        --red: #9a443d;
        --red-wash: #f8e9e7;
    }
    .stApp { background: var(--canvas); color: var(--ink); }
    [data-testid="stHeader"] { background: transparent; }
    .block-container {
        max-width: 1120px;
        padding: 2.7rem 2rem 4rem;
    }
    h1, h2, h3 { color: var(--ink); letter-spacing: -0.035em; }
    h1 { font-size: clamp(2rem, 4vw, 3.15rem); line-height: 1.08; }
    h2 { font-size: 1.55rem; }
    p, label, .stCaption { color: var(--muted); }
    .brand-line {
        display: flex;
        align-items: center;
        gap: .65rem;
        margin: 0 0 1.6rem;
        color: var(--ink);
        font-size: .9rem;
        font-weight: 650;
    }
    .brand-mark {
        display: inline-block;
        width: .7rem;
        height: 1.35rem;
        border-radius: 2px;
        background: var(--blue);
    }
    .brand-version {
        color: var(--muted);
        font-size: .8rem;
        font-weight: 500;
    }
    .intro { max-width: 670px; margin: .4rem 0 1.8rem; }
    .section-label {
        margin: .1rem 0 .55rem;
        color: var(--ink);
        font-size: 1.05rem;
        font-weight: 650;
    }
    .field-note { margin: -.3rem 0 .8rem; color: var(--muted); font-size: .88rem; }
    [data-testid="stFileUploaderDropzone"] {
        min-height: 9rem;
        border: 1px dashed #91a7b8;
        border-radius: 9px;
        background: rgba(255,255,255,.82) !important;
    }
    [data-testid="stFileUploaderDropzone"] button {
        border: 1px solid #c2d0db !important;
        background: #e5edf3 !important;
        color: var(--ink) !important;
        opacity: 1 !important;
    }
    [data-testid="stFileUploaderDropzone"] small,
    [data-testid="stCaptionContainer"],
    [data-testid="stCaptionContainer"] p {
        color: var(--muted) !important;
        opacity: 1 !important;
    }
    [data-testid="stButton"] button {
        border: 1px solid #c2d0db !important;
        border-radius: 8px;
        background: #e5edf3 !important;
        color: var(--ink) !important;
        opacity: 1 !important;
    }
    [data-testid="stButton"] button:hover { background: #d9e5ed !important; }
    [data-testid="stButton"] button * { color: var(--ink) !important; opacity: 1 !important; }
    .stTextArea textarea {
        min-height: 220px;
        border-color: #b9c8d4;
        border-radius: 9px;
        background: var(--paper);
        color: var(--ink);
        font-size: 16px;
        line-height: 1.6;
    }
    .stTextArea textarea:focus-visible {
        border-color: var(--blue);
        box-shadow: 0 0 0 2px rgba(36,93,141,.18);
    }
    .stTextArea textarea::placeholder { color: #687b8b; opacity: 1; }
    .stTextArea textarea:disabled {
        color: var(--ink) !important;
        -webkit-text-fill-color: var(--ink) !important;
        background: #f7fafc !important;
        opacity: 1 !important;
    }
    div[data-testid="stFormSubmitButton"] button {
        min-height: 3rem;
        margin-top: .35rem;
        border: 0;
        border-radius: 8px;
        background: var(--blue);
        color: white !important;
        font-weight: 650;
        opacity: 1 !important;
    }
    [data-testid="stFormSubmitButton"] button * { color: white !important; opacity: 1 !important; }
    div[data-testid="stFormSubmitButton"] button:hover { background: var(--blue-deep); }
    div[data-testid="stFormSubmitButton"] button:focus-visible {
        outline: 3px solid #7da6c8;
        outline-offset: 2px;
    }
    .results-rule { height: 1px; margin: 2.2rem 0 1.7rem; background: var(--line); }
    .result-summary {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: .7rem 1rem;
        margin: 1rem 0 1.2rem;
        color: var(--ink);
    }
    .result-counts { display: flex; flex-wrap: wrap; gap: .5rem; }
    .count, .verdict {
        display: inline-flex;
        align-items: center;
        width: fit-content;
        border-radius: 99px;
        padding: .28rem .7rem;
        font-size: .82rem;
        font-weight: 650;
    }
    .supported { color: var(--green); background: var(--green-wash); }
    .contradicted, .not_found { color: var(--red); background: var(--red-wash); }
    .unsupported, .needs_review { color: var(--amber); background: var(--amber-wash); }
    .count { font-weight: 550; }
    div[data-testid="stVerticalBlockBorderWrapper"] {
        border-color: var(--line);
        border-radius: 9px;
        background: rgba(255,255,255,.72);
    }
    div[data-testid="stExpander"] details { border-color: var(--line); }
    @media (max-width: 740px) {
        .block-container { padding: 1.5rem 1rem 2.6rem; }
        div[data-testid="stHorizontalBlock"] {
            flex-direction: column;
            gap: .75rem;
        }
        div[data-testid="stHorizontalBlock"] > div[data-testid="column"] {
            width: 100% !important;
            flex: 1 1 auto;
        }
        .brand-line { margin-bottom: 1.25rem; }
        .intro { margin-bottom: 1.35rem; }
        .stTextArea textarea { min-height: 190px; }
        .result-summary { align-items: flex-start; flex-direction: column; }
    }
    @media (prefers-reduced-motion: reduce) {
        *, *::before, *::after {
            scroll-behavior: auto !important;
            transition-duration: .01ms !important;
        }
    }
    </style>""",
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="brand-line"><span class="brand-mark"></span>'
    '<span>Policy claim checker</span>'
    '<span class="brand-version">Version 2</span></div>',
    unsafe_allow_html=True,
)
title_column, example_column = st.columns([3, 1], gap="medium")
with title_column:
    st.title("Check an AI answer against your policy")
with example_column:
    if st.button("Load example test", type="secondary", use_container_width=True):
        st.session_state["example_policy_text"] = EXAMPLE_CASE["reference"]
        st.session_state["answer_input"] = EXAMPLE_CASE["answer"]
        st.session_state.pop("policy_upload", None)
        st.session_state.pop("policy_check_results", None)

st.markdown(
    '<p class="intro">Add the policy, paste the answer, and review each claim '
    'against the most relevant policy passages.</p>',
    unsafe_allow_html=True,
)
example_policy_text = st.session_state.get("example_policy_text", "")
if example_policy_text:
    st.caption("Example test loaded: the sample policy and answer are ready to check.")

with st.form("policy_check_form", clear_on_submit=False):
    policy_column, answer_column = st.columns([0.9, 1.1], gap="medium")
    with policy_column:
        st.markdown('<div class="section-label">Policy document</div>', unsafe_allow_html=True)
        st.markdown('<div class="field-note">PDF, TXT, or Markdown</div>', unsafe_allow_html=True)
        policy_file = st.file_uploader(
            "Upload a policy document",
            type=["pdf", "txt", "md"],
            label_visibility="collapsed",
            help="PDFs need selectable text. Scanned image PDFs need OCR first.",
            key="policy_upload",
        )
        if example_policy_text and policy_file is None:
            st.markdown("**Example policy document**")
            st.text_area(
                "Example policy document preview",
                value=example_policy_text,
                height=180,
                disabled=True,
                label_visibility="collapsed",
                key="example_policy_preview",
            )
    with answer_column:
        st.markdown('<div class="section-label">AI answer</div>', unsafe_allow_html=True)
        st.markdown('<div class="field-note">Paste the answer you want to review</div>', unsafe_allow_html=True)
        answer_text = st.text_area(
            "Paste the AI answer",
            placeholder="Paste the full answer here. Each sentence will be checked as a claim.",
            height=220,
            label_visibility="collapsed",
            key="answer_input",
        )

    submitted = st.form_submit_button(
        "Check answer",
        type="primary",
        use_container_width=True,
    )

if submitted:
    st.session_state.pop("policy_check_results", None)
    example_policy_text = st.session_state.get("example_policy_text", "")
    if policy_file is None and not example_policy_text:
        st.error("Upload a policy document before checking the answer.")
    elif not answer_text.strip():
        st.error("Paste an AI answer before checking it.")
    else:
        try:
            policy_name = policy_file.name if policy_file is not None else "Built-in example policy"
            policy_bytes = (
                policy_file.getvalue()
                if policy_file is not None
                else example_policy_text.encode("utf-8")
            )
            fingerprint = hashlib.sha256(
                POLICY_INDEX_VERSION.encode("utf-8")
                + b"\0"
                + policy_name.encode("utf-8")
                + b"\0"
                + policy_bytes
            ).hexdigest()
            if st.session_state.get("policy_index_fingerprint") == fingerprint:
                policy_index = st.session_state["policy_index"]
            else:
                with st.spinner("Splitting and indexing the policy…"):
                    passages = (
                        read_policy_passages(policy_file)
                        if policy_file is not None
                        else chunk_policy_text(example_policy_text, policy_name)
                    )
                    if not passages:
                        raise ValueError(
                            "No selectable text was found. Scanned PDFs need OCR first."
                        )
                    policy_index = BM25Index(passages)
                    st.session_state["policy_index_fingerprint"] = fingerprint
                    st.session_state["policy_index"] = policy_index

            with st.spinner("Checking each claim against the best passages…"):
                model = cached_nli_model()
                results = check_claims(answer_text, policy_index, model, top_k=8)
            st.session_state["policy_check_results"] = {
                "items": results,
                "policy_name": policy_name,
            }
        except ValueError as exc:
            st.error(str(exc))
        except Exception as exc:
            st.error(
                "Could not finish the check. Confirm the dependencies are installed "
                "and the first-run model download can reach Hugging Face."
            )
            st.caption(str(exc))

saved_results = st.session_state.get("policy_check_results")
if saved_results:
    render_results(saved_results["items"], saved_results["policy_name"])
