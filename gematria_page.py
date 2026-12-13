
import streamlit as st
import pandas as pd
import json

from cipher_engine import (
    crack_substitution_runes,
    run_liber_primus_attack_suite,
)
from languages import LANGUAGE_OPTIONS
from sequence_engine import analyze_rune_sequence
from research_storage import (
    save_rune_analysis,
    get_rune_analyses,
    get_liber_primus_pages,
    get_liber_primus_page,
)

from gematria import (
    GEMATRIA,
    convert_to_indices,
    convert_to_primes,
    indices_to_runes,
    gematria_sum,
    runes_to_latin,
)


def render_gematria_page():

    st.subheader("Load from Page Library")

    library_pages = get_liber_primus_pages()

    st.session_state.setdefault("gematria_page_id", None)

    if library_pages:
        page_options = {
            f"{item['page_code']} — {item['title']}": item["id"]
            for item in library_pages
        }

        selected_page = st.selectbox(
            "Select a saved page",
            ["Manual input"] + list(page_options.keys())
        )

        if selected_page == "Manual input":
            st.session_state["gematria_page_id"] = None

        else:
            selected_id = page_options[selected_page]

            if st.button("Load selected page"):
                page_data = get_liber_primus_page(selected_id)

                if page_data:
                    st.session_state["gematria_input"] = (
                        page_data["transcription"]
                    )
                    st.session_state["gematria_page_id"] = selected_id
                    st.success("Page loaded into Gematria Primus!")

    else:
        st.info("No saved pages in the library yet.")
        st.session_state["gematria_page_id"] = None

    raw_text = st.text_area(
        "Insert runes here",
        placeholder="ᚠᚢᚦᚩ...",
        height=150,
        key="gematria_input"
    )

    if st.button("Analyze runes", type="primary"):

        rune_text = "".join(raw_text.split())

        if not rune_text:
            st.warning("Insert some runes first.")
            st.session_state.pop("gematria_analysis", None)
            st.session_state.pop("gematria_rune_text", None)
            st.session_state.pop("gematria_raw_text", None)
            st.session_state.pop("gematria_analysis_page_id", None)
            st.session_state.pop("gematria_cipher_sweep", None)

        else:
            sequence = analyze_rune_sequence(rune_text)

            st.session_state["gematria_analysis"] = sequence
            st.session_state["gematria_rune_text"] = rune_text
            st.session_state["gematria_raw_text"] = raw_text
            st.session_state.pop("gematria_cipher_sweep", None)

            # Save the page ID together with this specific analysis
            st.session_state["gematria_analysis_page_id"] = (
                st.session_state.get("gematria_page_id")
            )

    sequence = st.session_state.get("gematria_analysis")
    rune_text = st.session_state.get("gematria_rune_text")
    preserved_raw_text = st.session_state.get("gematria_raw_text", rune_text)

    if sequence and rune_text:

        if "error" in sequence:
            st.warning(sequence["error"])
            return

        indices_result = convert_to_indices(rune_text)
        primes_result = convert_to_primes(rune_text)
        sum_result = gematria_sum(rune_text)

        st.subheader("3. Analysis results")

        col1, col2, col3 = st.columns(3)

        col1.metric("Rune count", len(rune_text))
        col2.metric("Recognized", len(indices_result["indices"]))
        col3.metric("Gematria sum", sum_result["sum"])

        st.markdown("**Direct Gematria Primus transliteration**")
        st.code(runes_to_latin(preserved_raw_text, preserve_separators=True))

        st.markdown("**Rune indices (0–28)**")
        st.code(str(indices_result["indices"]))

        st.markdown("**Prime values**")
        st.code(str(primes_result["values"]))

        st.markdown("**Unknown symbols**")

        if indices_result["unknown"]:
            st.warning(str(indices_result["unknown"]))
        else:
            st.success("No unknown symbols found.")

        st.markdown("**Reverse conversion**")
        st.code(indices_to_runes(indices_result["indices"]))

        st.divider()
        st.subheader("4. Numerical Sequence Analysis")

        st.markdown("**Difference Sequence (mod 29)**")
        st.code(str(sequence["difference_sequence"]))

        st.markdown("**Signed Differences**")
        st.code(str(sequence["signed_differences"]))

        st.markdown("**Difference Frequency**")
        st.write(sequence["difference_frequency"])

        st.divider()
        st.subheader("5. Rune Distribution")

        st.dataframe(
            sequence["distribution"],
            use_container_width=True,
            hide_index=True
        )

        st.divider()
        st.subheader("6. Repeated Sequences")

        if sequence["repeated_sequences"]:
            st.dataframe(
                sequence["repeated_sequences"],
                use_container_width=True,
                hide_index=True
            )
        else:
            st.info("No repeated sequences found.")

        st.divider()
        st.subheader("7. Periodicity")

        if sequence["periodicity"]:
            st.dataframe(
                sequence["periodicity"],
                use_container_width=True,
                hide_index=True
            )
        else:
            st.info("Not enough runes for periodicity analysis.")

        st.divider()
        st.subheader("Liber Primus Cipher Sweep (mod 29)")

        target_language = st.selectbox(
            "Target language",
            options=LANGUAGE_OPTIONS,
            key="gematria_target_language",
        )

        custom_keys_input = st.text_input(
            "Additional candidate keys (comma-separated, optional)",
            placeholder="DIVINITY, VERITAS, WYRD, LOGOS",
            key="gematria_custom_keys",
        )
        include_affine = st.checkbox(
            "Include full Affine mod-29 sweep (812 transforms)",
            value=False,
            key="gematria_include_affine",
        )

        col_sw1, col_sw2 = st.columns(2)

        if col_sw1.button("Run Liber Primus Cipher Sweep"):
            custom_keys = [
                k.strip() for k in custom_keys_input.split(",") if k.strip()
            ]
            with st.spinner("Testing mod-29 ciphers (including auto-Vigenere & dead languages)..."):
                sweep_results = run_liber_primus_attack_suite(
                    preserved_raw_text,
                    custom_keys=custom_keys,
                    include_affine=include_affine,
                    target_language=target_language,
                    top_n=12,
                )
            st.session_state["gematria_cipher_sweep"] = sweep_results

        if col_sw2.button("Run Rune Substitution Solver"):
            with st.spinner("Solving 29-rune monoalphabetic substitution..."):
                sub_results = crack_substitution_runes(
                    preserved_raw_text,
                    restarts=12,
                    iterations=2000,
                    target_language=target_language,
                    top_n=5,
                )
            st.session_state["gematria_cipher_sweep"] = sub_results

        sweep_results = st.session_state.get("gematria_cipher_sweep")
        if sweep_results:
            best = sweep_results[0]
            best_lang = best.get("language", "English")
            if best["likelihood"] == "High":
                st.success(
                    f"High-confidence decryption found [{best_lang}] ({best['method']} — {best['params']})"
                )
            elif best["likelihood"] == "Medium":
                st.info(
                    f"Partial/medium-confidence candidate [{best_lang}] ({best['method']} — {best['params']})"
                )
            else:
                st.warning(
                    "No readable decryption found among tested ciphers and languages "
                    "(best candidate still looks like ciphertext/noise)."
                )
            st.dataframe(
                pd.DataFrame([
                    {
                        "Language": item.get("language", "English"),
                        "Method": item["method"],
                        "Parameters": json.dumps(item["params"], ensure_ascii=False),
                        "Likelihood": item["likelihood"],
                        "Confidence %": round(item.get("english_confidence", 0.0) * 100, 1),
                        "Combined Score": item["combined_score"],
                        "Quadgram": item["quadgram_score"],
                        "Dictionary %": round(item["dictionary_score"] * 100, 1),
                        "Plaintext Preview": item["plaintext"][:120],
                    }
                    for item in sweep_results
                ]),
                use_container_width=True,
                hide_index=True,
            )
            st.markdown(
                f"**Top Candidate ({best['method']} — {best['params']})**"
            )
            st.code(best["plaintext"])

        st.caption(
            "These results describe mathematical patterns. "
            "They do not independently prove a decryption."
        )

        if st.button("Save this analysis"):

            analysis_id = save_rune_analysis(
                rune_text,
                sequence,
                page_id=st.session_state.get(
                    "gematria_analysis_page_id"
                )
            )

            st.success(
                f"Analysis #{analysis_id} saved successfully!"
            )

    st.divider()
    st.subheader("8. Research History")

    saved_analyses = get_rune_analyses()

    if saved_analyses:

        for item in saved_analyses:

            with st.expander(
                f"Analysis #{item['id']} — {item['created_at']}"
            ):

                page_id = item.get("page_id")

                if page_id is not None:
                    page_data = get_liber_primus_page(page_id)

                    if page_data:
                        st.write(
                            f"**Source page:** "
                            f"{page_data['page_code']} — "
                            f"{page_data['title']}"
                        )
                    else:
                        st.write(
                            f"**Source page ID:** {page_id} "
                            "(page not found)"
                        )
                else:
                    st.write("**Source page:** Manual input")

                st.write("Original runes:")
                st.code(item["original_text"])

                st.write("Saved results:")
                st.json(json.loads(item["results_json"]))

    else:
        st.info("No saved analyses yet.")
