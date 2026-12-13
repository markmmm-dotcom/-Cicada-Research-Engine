
import json
import sqlite3
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from ai_researchers import (
    RESEARCHER_PROFILES,
    evaluate_hypothesis_with_skeptic,
    run_research_pipeline,
    run_single_researcher,
    transcribe_liber_primus_image,
)
from analysis_engine import analyze_text
from cipher_engine import (
    crack_substitution_latin,
    crack_substitution_runes,
    run_classical_attack_suite,
    run_liber_primus_attack_suite,
)
from gematria import contains_runes
from gematria_page import render_gematria_page
from languages import LANGUAGE_OPTIONS
from gemini_client import (
    AVAILABLE_MODELS,
    GeminiAPIError,
    get_api_key,
    get_default_model,
    is_gemini_configured,
    save_api_key_to_env,
    test_connection,
)
from liber_primus_library import render_library_page
from page_comparison import render_page_comparison
from quadgram_model import CPU_WORKERS
from research_storage import (
    add_liber_primus_page,
    get_ai_research_runs,
    get_liber_primus_page,
    get_liber_primus_pages,
    save_ai_research_run,
    save_rune_analysis,
    update_hypothesis_status,
)
from sequence_engine import analyze_rune_sequence

# =====================================
# CICADA RESEARCH ENGINE
# Version 0.4.0
# =====================================

DB_PATH = Path(__file__).parent / "research.db"


# ---------- PAGE CONFIGURATION ----------

st.set_page_config(
    page_title="Cicada Research Engine",
    page_icon="🔎",
    layout="wide"
)


# ---------- DATABASE ----------

def get_connection():
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_database():
    with get_connection() as db:

        db.execute("""
            CREATE TABLE IF NOT EXISTS experiments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                description TEXT,
                created_at TEXT NOT NULL
            )
        """)

        db.execute("""
            CREATE TABLE IF NOT EXISTS hypotheses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                content TEXT NOT NULL,
                researcher TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'Unverified',
                created_at TEXT NOT NULL
            )
        """)


def get_experiments():
    with get_connection() as db:
        return db.execute(
            "SELECT * FROM experiments ORDER BY id DESC"
        ).fetchall()


def get_hypotheses():
    with get_connection() as db:
        return db.execute(
            "SELECT * FROM hypotheses ORDER BY id DESC"
        ).fetchall()


def add_experiment(title, description):
    with get_connection() as db:
        db.execute(
            """
            INSERT INTO experiments (title, description, created_at)
            VALUES (?, ?, ?)
            """,
            (
                title,
                description,
                datetime.now().isoformat(timespec="seconds")
            )
        )


def add_hypothesis(content, researcher, status="Unverified"):
    with get_connection() as db:
        db.execute(
            """
            INSERT INTO hypotheses
            (content, researcher, status, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (
                content,
                researcher,
                status,
                datetime.now().isoformat(timespec="seconds")
            )
        )


def persist_pipeline_results(pipeline_result, input_text, page_id=None):
    """Saves a 3-agent AI investigation as an experiment, hypotheses, rune analysis, and run record."""
    page_label = pipeline_result["page_label"]
    model = pipeline_result["model"]
    skeptic = pipeline_result["skeptic"]
    crypto = pipeline_result["cryptographer"]
    pattern = pipeline_result["pattern_hunter"]
    verdict = skeptic.get("overall_verdict", "Inconclusive")

    if contains_runes(input_text):
        seq = analyze_rune_sequence(input_text)
        if "error" not in seq:
            save_rune_analysis(input_text, seq, page_id=page_id)

    top_candidates = pipeline_result.get("top_candidates", [])
    best_line = ""
    if top_candidates:
        best = top_candidates[0]
        best_line = (
            f"\nTop candidate: {best['method']} {best['params']} "
            f"(Score: {best['combined_score']}, Likelihood: {best['likelihood']})\n"
            f"Preview: {best['plaintext'][:200]}"
        )

    description = (
        f"Model: {model} | Verdict: {verdict}\n\n"
        f"Cryptographer: {crypto.get('summary', '')}\n\n"
        f"Pattern Hunter: {pattern.get('summary', '')}\n\n"
        f"Skeptic: {skeptic.get('summary', '')}"
        f"{best_line}"
    )
    add_experiment(f"AI Investigation — {page_label}", description)

    # Prefer Skeptic-audited verdicts when present
    verdict_items = skeptic.get("hypothesis_verdicts") or []
    saved_hypotheses = set()

    for item in verdict_items:
        if not isinstance(item, dict):
            continue
        hyp_text = str(item.get("hypothesis", "")).strip()
        researcher = str(item.get("researcher", "Cryptographer")).strip()
        status = str(item.get("status", "Unverified")).strip()
        reason = str(item.get("reason", "")).strip()
        if not hyp_text or hyp_text in saved_hypotheses:
            continue
        if researcher not in ("Cryptographer", "Pattern Hunter", "Skeptic", "Human Researcher"):
            researcher = "Cryptographer"
        if status not in ("Verified", "Plausible", "Unverified", "Refuted"):
            status = "Unverified"
        full_content = f"[{page_label}] {hyp_text}"
        if reason:
            full_content += f" — Skeptic note: {reason}"
        add_hypothesis(full_content, researcher, status=status)
        saved_hypotheses.add(hyp_text)

    if not saved_hypotheses:
        for hyp in crypto.get("hypotheses", []):
            if str(hyp).strip():
                add_hypothesis(f"[{page_label}] {str(hyp).strip()}", "Cryptographer")
        for hyp in pattern.get("hypotheses", []):
            if str(hyp).strip():
                add_hypothesis(f"[{page_label}] {str(hyp).strip()}", "Pattern Hunter")

    save_ai_research_run(
        page_label=page_label,
        model=model,
        verdict=verdict,
        input_excerpt=input_text,
        results=pipeline_result,
    )


# ---------- INITIALIZATION ----------

initialize_database()

st.session_state.setdefault("gemini_api_key", get_api_key())
st.session_state.setdefault("gemini_model", get_default_model())

active_api_key = get_api_key(st.session_state.get("gemini_api_key"))
active_model = get_default_model(st.session_state.get("gemini_model"))
gemini_connected = is_gemini_configured(active_api_key)

experiments = get_experiments()
hypotheses = get_hypotheses()


# ---------- SIDEBAR ----------

st.sidebar.title("CICADA RESEARCH")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "AI Researchers",
        "Page Comparison",
        "Liber Primus",
        "Page Library",
        "Text Analysis",
        "Gematria Primus",
        "Experiments",
        "Knowledge Base"
    ]
)

st.sidebar.divider()
st.sidebar.caption("Version 0.4.0")
st.sidebar.caption("Database: Connected")
st.sidebar.caption(f"Compute: {CPU_WORKERS} CPU threads + NumPy SIMD")
st.sidebar.caption(
    f"Gemini API: Connected ({active_model})"
    if gemini_connected
    else "Gemini API: Not configured"
)


# ---------- DASHBOARD ----------

if page == "Dashboard":

    st.header("Research Dashboard")

    col1, col2, col3 = st.columns(3)

    col1.metric("AI Researchers", "3 / 3" if gemini_connected else "0 / 3")
    col2.metric("Experiments", len(experiments))
    col3.metric("Hypotheses", len(hypotheses))

    st.divider()

    st.subheader("Laboratory Status")

    st.success("Application initialized")
    st.success("SQLite database connected")
    st.success("Text analysis engine available")
    st.success("Liber Primus cipher & Gematria engine available")

    if gemini_connected:
        st.success(f"Gemini API configured ({active_model}) — 3 AI Researchers active")
    else:
        st.info(
            "Gemini API key is not configured yet. "
            "Open the AI Researchers page to add your GEMINI_API_KEY."
        )

    st.subheader("Recent Experiments")

    for item in experiments[:5]:
        with st.container(border=True):
            st.write(f"**{item['title']}**")
            st.caption(item["created_at"])

    st.subheader("Recent Hypotheses")

    for item in hypotheses[:5]:
        with st.container(border=True):
            st.write(item["content"])
            st.caption(
                f"Researcher: {item['researcher']} | "
                f"Status: {item['status']}"
            )


# ---------- AI RESEARCHERS ----------

elif page == "AI Researchers":

    st.header("AI Research Team")

    researchers = {
        name: profile["description"]
        for name, profile in RESEARCHER_PROFILES.items()
    }

    for name, description in researchers.items():

        with st.container(border=True):
            st.subheader(name)
            st.write(description)
            if gemini_connected:
                st.success(f"Connected — Gemini API ({active_model})")
            else:
                st.warning("Not connected")

    st.divider()

    with st.expander(
        "Gemini API Configuration",
        expanded=not gemini_connected
    ):
        api_key_input = st.text_input(
            "Gemini API Key",
            value=st.session_state.get("gemini_api_key", ""),
            type="password",
            placeholder="AQ.... (или AIza...)",
            help="Supports both new AQ. keys and legacy AIza... keys. Loaded from GEMINI_API_KEY in .env or environment."
        )

        model_options = list(AVAILABLE_MODELS)
        if active_model not in model_options:
            model_options.insert(0, active_model)

        selected_model = st.selectbox(
            "Gemini Model",
            options=model_options,
            index=model_options.index(active_model),
        )

        col_cfg1, col_cfg2, col_cfg3 = st.columns(3)

        if col_cfg1.button("Apply Settings", type="primary"):
            st.session_state["gemini_api_key"] = api_key_input.strip()
            st.session_state["gemini_model"] = selected_model
            st.success("Gemini settings applied for this session.")
            st.rerun()

        if col_cfg2.button("Save to .env"):
            if not api_key_input.strip():
                st.warning("Enter a Gemini API key first.")
            else:
                save_api_key_to_env(api_key_input.strip(), selected_model)
                st.session_state["gemini_api_key"] = api_key_input.strip()
                st.session_state["gemini_model"] = selected_model
                st.success("Saved GEMINI_API_KEY and GEMINI_MODEL to .env!")
                st.rerun()

        if col_cfg3.button("Test Connection"):
            with st.spinner("Testing Gemini API connection..."):
                check = test_connection(
                    api_key=api_key_input.strip() or active_api_key,
                    model=selected_model,
                )
            if check["ok"]:
                st.success(check["message"])
            else:
                st.error(check["message"])

    st.divider()
    st.subheader("Liber Primus AI Investigation")

    library_pages = get_liber_primus_pages()
    source_options = ["Manual input"] + [
        f"{p['page_code']} — {p['title']}" for p in library_pages
    ]
    page_id_map = {
        f"{p['page_code']} — {p['title']}": p["id"] for p in library_pages
    }

    # Auto-select LP-18 on first load so user can start with a single click
    if "ai_target_source" not in st.session_state:
        default_lp18 = next(
            (opt for opt in source_options if opt.startswith("LP-18 —")),
            source_options[1] if len(source_options) > 1 else "Manual input",
        )
        st.session_state["ai_target_source"] = default_lp18

    selected_source = st.selectbox(
        "Select research target",
        options=source_options,
        key="ai_target_source",
    )

    # Automatically load transcription whenever a library page is selected or changed
    if selected_source != "Manual input":
        if st.session_state.get("ai_loaded_source") != selected_source:
            loaded = get_liber_primus_page(page_id_map[selected_source])
            if loaded:
                st.session_state["ai_input_text"] = loaded["transcription"]
                st.session_state["ai_input_label"] = selected_source
                st.session_state["ai_loaded_source"] = selected_source

        if st.button("Load page transcription"):
            loaded = get_liber_primus_page(page_id_map[selected_source])
            if loaded:
                st.session_state["ai_input_text"] = loaded["transcription"]
                st.session_state["ai_input_label"] = selected_source
                st.session_state["ai_loaded_source"] = selected_source
                st.success(f"Loaded {selected_source}")
    else:
        st.session_state.setdefault("ai_input_label", "Manual input")

    ai_text = st.text_area(
        "Rune transcription or encrypted text to investigate",
        height=180,
        placeholder="Paste Liber Primus runes (ᚠᚢᚦᚩ...) or ciphertext here...",
        key="ai_input_text",
    )

    custom_keys_raw = st.text_input(
        "Custom candidate keys to test alongside AI proposals (comma-separated, optional)",
        placeholder="DIVINITY, FIRFUMFERENFE, INSTAR",
        key="ai_custom_keys",
    )

    user_question = st.text_input(
        "Specific research focus or question (optional)",
        placeholder="e.g. Check for interrupted-key Vigenere or totient offset patterns",
        key="ai_user_question",
    )

    ai_target_language = st.selectbox(
        "Target language",
        options=LANGUAGE_OPTIONS,
        key="ai_target_language",
    )

    run_mode = st.selectbox(
        "Execution mode",
        [
            "Full Team Pipeline (Cryptographer → Pattern Hunter → Skeptic)",
            "Cryptographer only",
            "Pattern Hunter only",
            "Skeptic only",
        ],
    )

    auto_save = st.checkbox(
        "Save results to Experiments & Knowledge Base",
        value=True,
    )

    if st.button("Run AI Investigation", type="primary", disabled=not gemini_connected):
        if not ai_text.strip():
            st.warning("Enter runes or ciphertext first.")
        else:
            custom_keys = [
                k.strip() for k in custom_keys_raw.split(",") if k.strip()
            ]
            label = (
                selected_source
                if selected_source != "Manual input"
                else "Manual input"
            )
            try:
                if run_mode.startswith("Full Team"):
                    with st.spinner(
                        "Running local cryptanalysis + Cryptographer → Pattern Hunter → Skeptic via Gemini..."
                    ):
                        pipeline_result = run_research_pipeline(
                            ai_text,
                            page_label=label,
                            api_key=active_api_key,
                            model=active_model,
                            custom_keys=custom_keys,
                            user_question=user_question,
                            target_language=ai_target_language,
                        )
                    st.session_state["last_ai_pipeline"] = pipeline_result
                    st.session_state.pop("last_single_ai", None)

                    if auto_save:
                        selected_pid = page_id_map.get(selected_source)
                        persist_pipeline_results(pipeline_result, ai_text, page_id=selected_pid)
                        st.success(
                            "Investigation completed and saved to Experiments, Knowledge Base & Gematria History!"
                        )
                    else:
                        st.success("Investigation completed!")
                else:
                    role = run_mode.replace(" only", "")
                    with st.spinner(f"Running {role} via Gemini ({active_model})..."):
                        single_result = run_single_researcher(
                            role,
                            ai_text,
                            api_key=active_api_key,
                            model=active_model,
                            custom_keys=custom_keys,
                            user_question=user_question,
                            target_language=ai_target_language,
                        )
                    st.session_state["last_single_ai"] = {
                        "role": role,
                        "page_label": label,
                        **single_result,
                    }
                    st.session_state.pop("last_ai_pipeline", None)

                    if auto_save:
                        out = single_result["output"]
                        add_experiment(
                            f"{role} Run — {label}",
                            f"Model: {active_model}\n\n{out.get('summary', '')}",
                        )
                        for hyp in out.get("hypotheses", []):
                            if str(hyp).strip():
                                add_hypothesis(f"[{label}] {str(hyp).strip()}", role)
                        st.success(f"{role} completed and saved to database!")
                    else:
                        st.success(f"{role} completed!")
            except GeminiAPIError as exc:
                st.error(str(exc))

    # Render full pipeline output
    pipeline_res = st.session_state.get("last_ai_pipeline")
    if pipeline_res:
        st.divider()
        skeptic_out = pipeline_res["skeptic"]
        crypto_out = pipeline_res["cryptographer"]
        pattern_out = pipeline_res["pattern_hunter"]

        verdict = skeptic_out.get("overall_verdict", "Inconclusive")
        tool_trace = pipeline_res.get("tool_trace", [])
        st.subheader(f"Investigation Results — {pipeline_res['page_label']}")
        c1, c2, c3 = st.columns(3)
        c1.metric("Skeptic Verdict", verdict)
        c2.metric("Model", pipeline_res["model"])
        c3.metric("Engine Tools Executed by AI", len(tool_trace))

        if tool_trace:
            with st.expander(f"Engine Tools Used by AI ({len(tool_trace)} calls across all modules)"):
                st.dataframe(
                    pd.DataFrame([
                        {
                            "Round": t["round"],
                            "Tool": t["tool"],
                            "Arguments": json.dumps(t["args"], ensure_ascii=False),
                            "Status": "OK" if t["ok"] else "Error",
                            "Reason": t.get("why", ""),
                        }
                        for t in tool_trace
                    ]),
                    use_container_width=True,
                    hide_index=True,
                )

        if pipeline_res.get("top_candidates"):
            st.markdown("**Top Python-Verified Decryption Candidates**")
            st.dataframe(
                pd.DataFrame([
                    {
                        "Source": item["source"],
                        "Language": item.get("language", "English"),
                        "Method": item["method"],
                        "Parameters": json.dumps(item["params"], ensure_ascii=False),
                        "Likelihood": item["likelihood"],
                        "Combined Score": item["combined_score"],
                        "Quadgram": item["quadgram_score"],
                        "Dictionary %": round(item["dictionary_score"] * 100, 1),
                        "Plaintext Preview": item["plaintext"][:120],
                    }
                    for item in pipeline_res["top_candidates"]
                ]),
                use_container_width=True,
                hide_index=True,
            )

        with st.container(border=True):
            st.subheader("Cryptographer")
            st.write(crypto_out.get("summary", ""))
            if crypto_out.get("likely_cipher_families"):
                st.markdown("**Likely Cipher Families**")
                for fam in crypto_out["likely_cipher_families"]:
                    st.write(f"- {fam}")
            if crypto_out.get("executed_tests"):
                st.markdown("**Python-Verified Gemini Proposals**")
                st.dataframe(
                    pd.DataFrame([
                        {
                            "Method": t.get("method"),
                            "Params": json.dumps(t.get("params"), ensure_ascii=False),
                            "Likelihood": t.get("likelihood"),
                            "Score": t.get("combined_score"),
                            "Rationale": t.get("rationale", ""),
                            "Plaintext": str(t.get("plaintext", ""))[:100],
                        }
                        for t in crypto_out["executed_tests"]
                    ]),
                    use_container_width=True,
                    hide_index=True,
                )

        with st.container(border=True):
            st.subheader("Pattern Hunter")
            st.write(pattern_out.get("summary", ""))
            if pattern_out.get("anomalies"):
                st.markdown("**Observed Mathematical Anomalies**")
                for anom in pattern_out["anomalies"]:
                    st.write(f"- {anom}")

        with st.container(border=True):
            st.subheader("Skeptic")
            st.write(skeptic_out.get("summary", ""))
            if skeptic_out.get("statistical_caveats"):
                st.markdown("**Statistical Caveats**")
                for cav in skeptic_out["statistical_caveats"]:
                    st.write(f"- {cav}")
            if skeptic_out.get("hypothesis_verdicts"):
                st.markdown("**Audited Hypotheses**")
                st.dataframe(
                    pd.DataFrame(skeptic_out["hypothesis_verdicts"]),
                    use_container_width=True,
                    hide_index=True,
                )
            if skeptic_out.get("recommended_next_steps"):
                st.markdown("**Recommended Next Steps**")
                for step in skeptic_out["recommended_next_steps"]:
                    st.write(f"- {step}")

    # Render single researcher output
    single_res = st.session_state.get("last_single_ai")
    if single_res:
        st.divider()
        out = single_res["output"]
        with st.container(border=True):
            st.subheader(f"{single_res['role']} — {single_res['page_label']}")
            st.write(out.get("summary", ""))
            if out.get("executed_tests"):
                st.dataframe(
                    pd.DataFrame([
                        {
                            "Method": t.get("method"),
                            "Params": json.dumps(t.get("params"), ensure_ascii=False),
                            "Likelihood": t.get("likelihood"),
                            "Score": t.get("combined_score"),
                            "Plaintext": str(t.get("plaintext", ""))[:110],
                        }
                        for t in out["executed_tests"]
                    ]),
                    use_container_width=True,
                    hide_index=True,
                )
            if out.get("anomalies"):
                for anom in out["anomalies"]:
                    st.write(f"- {anom}")
            if out.get("recommended_next_steps"):
                st.markdown("**Recommended Next Steps**")
                for step in out["recommended_next_steps"]:
                    st.write(f"- {step}")

    # Recent saved AI runs
    saved_runs = get_ai_research_runs(limit=10)
    if saved_runs:
        st.divider()
        st.subheader("Recent AI Investigation History")
        for run in saved_runs:
            with st.expander(
                f"Run #{run['id']} — {run['page_label']} | Verdict: {run['verdict']} ({run['created_at']})"
            ):
                st.caption(f"Model: {run['model']}")
                parsed_run = json.loads(run["results_json"])
                st.write("**Skeptic Summary:**", parsed_run.get("skeptic", {}).get("summary", ""))
                st.write("**Cryptographer Summary:**", parsed_run.get("cryptographer", {}).get("summary", ""))
                st.write("**Pattern Hunter Summary:**", parsed_run.get("pattern_hunter", {}).get("summary", ""))


# ---------- LIBER PRIMUS ----------

elif page == "Liber Primus":

    st.header("Liber Primus Workspace")

    st.write("Research material and page analysis.")

    uploaded_file = st.file_uploader(
        "Upload a Liber Primus page",
        type=["png", "jpg", "jpeg", "txt"]
    )

    if uploaded_file:

        st.success(f"Loaded: {uploaded_file.name}")

        if uploaded_file.type.startswith("image"):
            st.image(uploaded_file)

            st.divider()
            if st.button(
                "Transcribe Runes with Gemini Vision",
                type="primary",
                disabled=not gemini_connected,
            ):
                with st.spinner("Gemini Vision is transcribing Gematria Primus runes..."):
                    try:
                        vision_res = transcribe_liber_primus_image(
                            uploaded_file.getvalue(),
                            mime_type=uploaded_file.type or "image/png",
                            api_key=active_api_key,
                            model=active_model,
                        )
                        st.session_state["lp_vision_result"] = vision_res
                    except GeminiAPIError as exc:
                        st.error(str(exc))

            if not gemini_connected:
                st.info("Configure Gemini API in AI Researchers to transcribe page images automatically.")

            vision_res = st.session_state.get("lp_vision_result")
            if vision_res:
                if vision_res.get("warning"):
                    st.warning(vision_res["warning"])
                st.metric("Recognized Gematria Primus Runes", vision_res["recognized_runes"])
                transcribed = st.text_area(
                    "Transcribed Runes (editable before saving)",
                    value=vision_res["transcription"],
                    height=200,
                    key="lp_vision_text",
                )

                with st.form("save_vision_to_library"):
                    new_code = st.text_input("Page ID", placeholder="LP-VISION-01")
                    new_title = st.text_input(
                        "Page Title",
                        value=f"Liber Primus — {Path(uploaded_file.name).stem}",
                    )
                    if st.form_submit_button("Save Transcription to Page Library"):
                        if not new_code.strip() or not new_title.strip() or not transcribed.strip():
                            st.warning("Fill in Page ID, Page Title, and transcription.")
                        else:
                            try:
                                pid = add_liber_primus_page(
                                    new_code.strip().upper(),
                                    new_title.strip(),
                                    transcribed,
                                    uploaded_file.name,
                                    f"Transcribed via Gemini Vision ({active_model})",
                                )
                                st.success(f"Saved to Page Library! Database ID: {pid}")
                            except sqlite3.IntegrityError:
                                st.error("This Page ID already exists. Choose a unique ID.")

        elif uploaded_file.name.endswith(".txt"):

            text_content = uploaded_file.getvalue().decode(
                "utf-8",
                errors="replace"
            )

            st.text_area(
                "Page content",
                text_content,
                height=250
            )

            with st.form("save_txt_workspace_to_library"):
                txt_code = st.text_input("Save to Page Library — Page ID", placeholder="LP-010")
                txt_title = st.text_input(
                    "Page Title",
                    value=f"Liber Primus — {Path(uploaded_file.name).stem}",
                )
                if st.form_submit_button("Save to Page Library"):
                    if not txt_code.strip() or not txt_title.strip():
                        st.warning("Enter both Page ID and Page Title.")
                    else:
                        try:
                            pid = add_liber_primus_page(
                                txt_code.strip().upper(),
                                txt_title.strip(),
                                text_content,
                                uploaded_file.name,
                                "Saved from Liber Primus Workspace",
                            )
                            st.success(f"Saved to Page Library! Database ID: {pid}")
                        except sqlite3.IntegrityError:
                            st.error("This Page ID already exists.")


# ---------- PAGE LIBRARY ----------

elif page == "Page Library":

    render_library_page()


# ---------- PAGE COMPARISON ----------

elif page == "Page Comparison":

    render_page_comparison()


# ---------- TEXT ANALYSIS ----------

elif page == "Text Analysis":

    st.header("Cryptographic Text Analysis")

    st.write(
        "Statistical analysis of encrypted text "
        "and rune transcriptions."
    )

    uploaded_text = st.file_uploader(
        "Upload a text file",
        type=["txt"],
        key="analysis_upload"
    )

    initial_text = ""

    if uploaded_text:
        initial_text = uploaded_text.getvalue().decode(
            "utf-8",
            errors="replace"
        )

    text_input = st.text_area(
        "Enter encrypted text or rune transcription",
        value=initial_text,
        height=220,
        placeholder="Paste your text here..."
    )

    if st.button("Run Analysis", type="primary"):

        if not text_input.strip():
            st.warning("Enter some text first.")
            st.session_state.pop("text_analysis_results", None)
            st.session_state.pop("text_analysis_source", None)
            st.session_state.pop("text_analysis_cipher_sweep", None)
            st.session_state.pop("text_analysis_ai", None)

        else:
            st.session_state["text_analysis_results"] = analyze_text(text_input)
            st.session_state["text_analysis_source"] = text_input
            st.session_state.pop("text_analysis_cipher_sweep", None)
            st.session_state.pop("text_analysis_ai", None)

    results = st.session_state.get("text_analysis_results")
    analyzed_source = st.session_state.get("text_analysis_source", "")

    if results and analyzed_source:

        st.success("Analysis completed!")

        st.divider()
        st.subheader("General Statistics")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Characters",
            results["character_count"]
        )

        col2.metric(
            "Unique Symbols",
            results["unique_characters"]
        )

        col3.metric(
            "Index of Coincidence",
            results["index_of_coincidence"]
        )

        col4.metric(
            "Entropy",
            results["entropy"]
        )

        st.divider()
        st.subheader("Character Frequency")

        frequency_data = [
            {
                "Character": char,
                "Count": values["count"],
                "Percentage": values["percentage"]
            }
            for char, values in results["frequency"].items()
        ]

        if frequency_data:
            st.dataframe(
                frequency_data,
                use_container_width=True,
                hide_index=True
            )

        st.divider()
        st.subheader("Period Analysis")

        st.caption(
            "Candidate periods ranked by average "
            "column index of coincidence."
        )

        period_data = results["period_analysis"]

        if period_data:

            st.dataframe(
                [
                    {
                        "Candidate Period": item["period"],
                        "Average IC": item["average_ic"]
                    }
                    for item in period_data
                ],
                use_container_width=True,
                hide_index=True
            )

        st.divider()
        st.subheader("Autocorrelation")

        autocorrelation_data = results["autocorrelation"]

        if autocorrelation_data:

            st.dataframe(
                [
                    {
                        "Shift": item["shift"],
                        "Matches": item["matches"],
                        "Match Percentage": item["percentage"]
                    }
                    for item in autocorrelation_data
                ],
                use_container_width=True,
                hide_index=True
            )

        st.divider()
        st.subheader("Repeated Sequences")

        repeated_data = [
            {
                "Sequence": sequence,
                "Occurrences": count
            }
            for sequence, count
            in results["repeated_sequences"].items()
        ]

        if repeated_data:

            st.dataframe(
                repeated_data,
                use_container_width=True,
                hide_index=True
            )

        else:
            st.info("No repeated sequences found.")

        st.divider()
        st.subheader("Automated Cipher Solver")

        ta_language = st.selectbox(
            "Target language",
            options=LANGUAGE_OPTIONS,
            key="ta_target_language",
        )

        c_btn1, c_btn2, c_btn3 = st.columns(3)

        if c_btn1.button("Run Cipher Sweep"):
            with st.spinner("Testing candidate ciphers across selected language(s)..."):
                if contains_runes(analyzed_source):
                    sweep = run_liber_primus_attack_suite(
                        analyzed_source,
                        target_language=ta_language,
                        top_n=10,
                    )
                else:
                    sweep = run_classical_attack_suite(
                        analyzed_source,
                        target_language=ta_language,
                        top_n=10,
                    )
                st.session_state["text_analysis_cipher_sweep"] = sweep

        if c_btn2.button("Run Substitution Solver"):
            with st.spinner("Running hybrid substitution solver..."):
                if contains_runes(analyzed_source):
                    sub_results = crack_substitution_runes(
                        analyzed_source,
                        restarts=12,
                        iterations=2000,
                        target_language=ta_language,
                        top_n=3,
                    )
                else:
                    sub_results = crack_substitution_latin(
                        analyzed_source,
                        restarts=15,
                        iterations=3000,
                        target_language=ta_language,
                        top_candidates=3,
                    )
                st.session_state["text_analysis_cipher_sweep"] = sub_results

        if c_btn3.button("Ask Gemini Cryptographer", disabled=not gemini_connected):
            with st.spinner(f"Gemini Cryptographer ({active_model}) is analyzing..."):
                try:
                    ai_res = run_single_researcher(
                        "Cryptographer",
                        analyzed_source,
                        api_key=active_api_key,
                        model=active_model,
                        target_language=ta_language,
                    )
                    st.session_state["text_analysis_ai"] = ai_res["output"]
                except GeminiAPIError as exc:
                    st.error(str(exc))

        cipher_sweep = st.session_state.get("text_analysis_cipher_sweep")
        if cipher_sweep:
            st.dataframe(
                pd.DataFrame([
                    {
                        "Language": item.get("language", "English"),
                        "Method": item["method"],
                        "Parameters": json.dumps(item["params"], ensure_ascii=False),
                        "Likelihood": item["likelihood"],
                        "Combined Score": item["combined_score"],
                        "Quadgram": item["quadgram_score"],
                        "Dictionary %": round(item["dictionary_score"] * 100, 1),
                        "Plaintext": item["plaintext"][:120],
                    }
                    for item in cipher_sweep
                ]),
                use_container_width=True,
                hide_index=True,
            )

        ta_ai = st.session_state.get("text_analysis_ai")
        if ta_ai:
            with st.container(border=True):
                st.subheader("Gemini Cryptographer Assessment")
                st.write(ta_ai.get("summary", ""))
                if ta_ai.get("executed_tests"):
                    st.dataframe(
                        pd.DataFrame([
                            {
                                "Method": t.get("method"),
                                "Params": json.dumps(t.get("params"), ensure_ascii=False),
                                "Likelihood": t.get("likelihood"),
                                "Score": t.get("combined_score"),
                                "Plaintext": str(t.get("plaintext", ""))[:100],
                            }
                            for t in ta_ai["executed_tests"]
                        ]),
                        use_container_width=True,
                        hide_index=True,
                    )

        st.warning(
            "Statistical results are indicators, "
            "not proof of a successful decryption. "
            "Short texts can produce misleading patterns."
        )


# ---------- GEMATRIA PRIMUS ----------

elif page == "Gematria Primus":

    render_gematria_page()


# ---------- EXPERIMENTS ----------

elif page == "Experiments":

    st.header("Research Experiments")

    with st.form("experiment_form"):

        title = st.text_input("Experiment name")

        description = st.text_area(
            "Research description"
        )

        submitted = st.form_submit_button(
            "Create experiment"
        )

        if submitted:

            if title.strip():
                add_experiment(title.strip(), description.strip())
                st.success("Experiment saved to database!")
                st.rerun()

            else:
                st.warning("Enter an experiment name.")

    st.divider()

    st.subheader("Experiment History")

    experiments = get_experiments()

    if not experiments:
        st.info("No experiments created yet.")

    for item in experiments:

        with st.container(border=True):

            st.subheader(
                f"#{item['id']} — {item['title']}"
            )

            st.write(item["description"])
            st.caption(item["created_at"])


# ---------- KNOWLEDGE BASE ----------

elif page == "Knowledge Base":

    st.header("Research Knowledge Base")

    encyclopedia_file = Path(__file__).parent / "CICADA_3301_ENCYCLOPEDIA.md"
    if encyclopedia_file.exists():
        with st.expander("Cicada 3301 & Liber Primus — Full Reference Encyclopedia"):
            enc_text = encyclopedia_file.read_text(encoding="utf-8")
            st.markdown(enc_text)
            st.download_button(
                label="Download Encyclopedia (.md)",
                data=enc_text,
                file_name="CICADA_3301_ENCYCLOPEDIA.md",
                mime="text/markdown",
            )

    with st.form("hypothesis_form"):

        content = st.text_area(
            "Research hypothesis",
            height=120
        )

        researcher = st.selectbox(
            "Researcher",
            [
                "Cryptographer",
                "Pattern Hunter",
                "Skeptic",
                "Human Researcher"
            ]
        )

        submitted = st.form_submit_button(
            "Save hypothesis"
        )

        if submitted:

            if content.strip():

                add_hypothesis(
                    content.strip(),
                    researcher
                )

                st.success("Hypothesis saved!")
                st.rerun()

            else:
                st.warning("Enter a hypothesis.")

    st.divider()

    st.subheader("Saved Hypotheses")

    hypotheses = get_hypotheses()

    if not hypotheses:
        st.info("Knowledge base is empty.")

    status_options = ["Unverified", "Plausible", "Verified", "Refuted"]

    for item in hypotheses:

        with st.container(border=True):

            st.write(
                f"**Hypothesis #{item['id']}**"
            )

            st.write(item["content"])

            st.caption(
                f"Researcher: {item['researcher']}"
            )

            st.caption(
                f"Status: {item['status']}"
            )

            st.caption(item["created_at"])

            col_h1, col_h2, col_h3 = st.columns([2, 1, 2])
            current_idx = (
                status_options.index(item["status"])
                if item["status"] in status_options
                else 0
            )
            chosen_status = col_h1.selectbox(
                "Update status",
                options=status_options,
                index=current_idx,
                key=f"hyp_status_{item['id']}",
                label_visibility="collapsed",
            )
            if col_h2.button("Save status", key=f"save_hyp_status_{item['id']}"):
                update_hypothesis_status(item["id"], chosen_status)
                st.rerun()

            if col_h3.button(
                "Evaluate with AI Skeptic",
                key=f"skeptic_eval_{item['id']}",
                disabled=not gemini_connected,
            ):
                with st.spinner("Gemini Skeptic is evaluating hypothesis..."):
                    try:
                        evaluation = evaluate_hypothesis_with_skeptic(
                            item["content"],
                            researcher=item["researcher"],
                            api_key=active_api_key,
                            model=active_model,
                        )
                        rec_status = evaluation.get("recommended_status", "Unverified")
                        if rec_status in status_options:
                            update_hypothesis_status(item["id"], rec_status)
                        st.session_state[f"skeptic_feedback_{item['id']}"] = evaluation
                        st.rerun()
                    except GeminiAPIError as exc:
                        st.error(str(exc))

            feedback = st.session_state.get(f"skeptic_feedback_{item['id']}")
            if feedback:
                st.info(
                    f"**Skeptic ({feedback.get('recommended_status', 'Unverified')}):** "
                    f"{feedback.get('critique', '')}\n\n"
                    f"**Test plan:** {feedback.get('test_plan', '')}"
                )
