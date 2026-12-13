
import math
import streamlit as st
import pandas as pd

from analysis_engine import entropy, index_of_coincidence
from ai_researchers import compare_pages_with_ai
from gematria import gematria_sum
from gemini_client import GeminiAPIError, get_default_model, is_gemini_configured
from research_storage import get_liber_primus_page, get_liber_primus_pages
from sequence_engine import analyze_rune_sequence


def _cosine_similarity(vec_a, vec_b):
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return round(dot / (norm_a * norm_b), 4)


def render_page_comparison():

    st.title("Liber Primus — Page Comparison")
    st.caption(
        "Compare rune distributions and sequence patterns "
        "across selected pages."
    )

    pages = get_liber_primus_pages()

    if len(pages) < 2:
        st.info(
            "Add at least two pages to the Page Library "
            "before comparing them."
        )
        return

    page_options = {
        f"{page['page_code']} — {page['title']}": page["id"]
        for page in pages
    }

    selected_pages = st.multiselect(
        "Select pages to compare",
        options=list(page_options.keys()),
        default=list(page_options.keys())[:2]
    )

    if len(selected_pages) < 2:
        st.warning("Select at least two pages.")
        return

    results = []
    distributions = {}
    repeated_by_page = {}

    for selected_page in selected_pages:

        page_id = page_options[selected_page]
        page = get_liber_primus_page(page_id)
        transcription = page["transcription"]

        analysis = analyze_rune_sequence(transcription)

        if "error" in analysis:
            results.append({
                "Page": selected_page,
                "Rune count": 0,
                "Unknown symbols": len(analysis.get("unknown", [])),
                "Unique rune indices": 0,
                "Index of Coincidence": 0.0,
                "Entropy": 0.0,
                "Gematria Sum": 0,
            })
            distributions[selected_page] = [0.0] * 29
            repeated_by_page[selected_page] = set()
            continue

        rune_only = "".join(
            ch for ch in transcription
            if ch in {item["rune"] for item in analysis["distribution"]}
        )
        g_sum = gematria_sum(transcription)["sum"]

        results.append({
            "Page": selected_page,
            "Rune count": analysis["rune_count"],
            "Unknown symbols": len(analysis["unknown"]),
            "Unique rune indices": len(set(analysis["indices"])),
            "Index of Coincidence": index_of_coincidence(rune_only),
            "Entropy": entropy(rune_only),
            "Gematria Sum": g_sum,
        })

        distributions[selected_page] = [
            item["percentage"] for item in analysis["distribution"]
        ]
        repeated_by_page[selected_page] = {
            item["runes"]
            for item in analysis["repeated_sequences"]
            if item["length"] >= 2
        }

    st.divider()
    st.subheader("Comparison overview")

    dataframe = pd.DataFrame(results)

    st.dataframe(
        dataframe,
        use_container_width=True,
        hide_index=True
    )

    st.divider()
    st.subheader("Rune Distribution Similarity")

    similarity_rows = []
    for i, page_a in enumerate(selected_pages):
        for page_b in selected_pages[i + 1:]:
            similarity_rows.append({
                "Page A": page_a,
                "Page B": page_b,
                "Cosine Similarity": _cosine_similarity(
                    distributions[page_a],
                    distributions[page_b],
                ),
            })

    if similarity_rows:
        st.dataframe(
            pd.DataFrame(similarity_rows),
            use_container_width=True,
            hide_index=True,
        )

    st.divider()
    st.subheader("Shared Repeated Rune Sequences")

    sequence_membership = {}
    for page_name, seqs in repeated_by_page.items():
        for seq in seqs:
            sequence_membership.setdefault(seq, []).append(page_name)

    shared = [
        {
            "Rune Sequence": seq,
            "Length": len(seq),
            "Pages Count": len(page_list),
            "Pages": ", ".join(page_list),
        }
        for seq, page_list in sequence_membership.items()
        if len(page_list) >= 2
    ]
    shared.sort(key=lambda item: (-item["Length"], -item["Pages Count"]))

    if shared:
        st.dataframe(
            pd.DataFrame(shared[:30]),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No shared repeated rune sequences found across the selected pages.")

    api_key = st.session_state.get("gemini_api_key", "")
    model = st.session_state.get("gemini_model") or get_default_model()

    if is_gemini_configured(api_key):
        st.divider()
        if st.button("Compare with Gemini Pattern Hunter", type="primary"):
            with st.spinner("Pattern Hunter is comparing selected pages..."):
                try:
                    ai_report = compare_pages_with_ai(
                        {
                            "overview": results,
                            "distribution_similarity": similarity_rows,
                            "shared_sequences": shared[:20],
                        },
                        api_key=api_key,
                        model=model,
                    )
                    st.session_state["page_comparison_ai_report"] = ai_report
                except GeminiAPIError as exc:
                    st.error(str(exc))

        if st.session_state.get("page_comparison_ai_report"):
            st.subheader("Gemini Pattern Hunter Comparison")
            st.markdown(st.session_state["page_comparison_ai_report"])
