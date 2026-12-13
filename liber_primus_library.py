
import streamlit as st
import sqlite3

from research_storage import (
    add_liber_primus_page,
    get_liber_primus_pages,
    get_liber_primus_page,
    update_liber_primus_page,
    delete_liber_primus_page,
    get_page_versions,
)


def render_library_page():

    st.title("Liber Primus Page Library")
    st.caption("Central repository of Liber Primus research material")

    st.divider()
    st.subheader("Import transcription from TXT")

    with st.form("import_liber_primus_txt"):

        uploaded_file = st.file_uploader(
            "Choose a TXT file",
            type=["txt"]
        )

        import_page_code = st.text_input(
            "Page ID for imported file",
            placeholder="LP-002"
        )

        import_title = st.text_input(
            "Page title",
            placeholder="Liber Primus — Imported Page"
        )

        import_submitted = st.form_submit_button(
            "Import TXT",
            type="primary"
        )

        if import_submitted:

            if uploaded_file is None:
                st.warning("Choose a TXT file first.")

            elif not import_page_code.strip():
                st.warning("Enter a Page ID.")

            elif not import_title.strip():
                st.warning("Enter a page title.")

            else:
                try:
                    transcription = uploaded_file.getvalue().decode(
                        "utf-8-sig"
                    )

                    if not transcription.strip():
                        st.warning("The TXT file is empty.")

                    else:
                        page_id = add_liber_primus_page(
                            import_page_code.strip().upper(),
                            import_title.strip(),
                            transcription,
                            uploaded_file.name,
                            "Imported from TXT file"
                        )

                        st.success(
                            f"TXT imported successfully! Database ID: {page_id}"
                        )
                        st.rerun()

                except UnicodeDecodeError:
                    st.error(
                        "Cannot read this file as UTF-8. "
                        "Please save it using UTF-8 encoding."
                    )

                except sqlite3.IntegrityError:
                    st.error(
                        "This Page ID already exists."
                    )

    st.subheader("Add a new page")

    with st.form("add_liber_primus_page"):

        page_code = st.text_input(
            "Page ID",
            placeholder="LP-001"
        )

        title = st.text_input(
            "Page title",
            placeholder="Liber Primus — Page 1"
        )

        transcription = st.text_area(
            "Rune transcription",
            placeholder="Insert the original rune transcription...",
            height=200
        )

        source = st.text_input(
            "Source",
            placeholder="URL, book, archive, or transcription source"
        )

        notes = st.text_area(
            "Research notes",
            placeholder="Additional information..."
        )

        submitted = st.form_submit_button(
            "Add page",
            type="primary"
        )

        if submitted:

            if not page_code.strip():
                st.warning("Enter a page ID.")

            elif not title.strip():
                st.warning("Enter a page title.")

            elif not transcription.strip():
                st.warning("Enter the rune transcription.")

            else:
                try:
                    page_id = add_liber_primus_page(
                        page_code.strip().upper(),
                        title.strip(),
                        transcription,
                        source.strip(),
                        notes.strip()
                    )

                    st.success(
                        f"Page added successfully! Database ID: {page_id}"
                    )

                    st.rerun()

                except sqlite3.IntegrityError:
                    st.error(
                        "This Page ID already exists. "
                        "Choose a unique ID."
                    )

    st.divider()

    st.subheader("Saved pages")

    pages = get_liber_primus_pages()

    if not pages:
        st.info("The library is currently empty.")
        return

    st.metric("Total pages", len(pages))

    
    for item in pages:

        with st.expander(
            f"{item['page_code']} — {item['title']}"
        ):

            full_page = get_liber_primus_page(item["id"])

            if not full_page:
                st.warning("Page not found.")
                continue

            st.caption(f"Database ID: {item['id']}")

            with st.form(f"edit_page_{item['id']}"):

                edited_title = st.text_input(
                    "Page title",
                    value=full_page["title"]
                )

                edited_transcription = st.text_area(
                    "Rune transcription",
                    value=full_page["transcription"],
                    height=180
                )

                edited_source = st.text_input(
                    "Source",
                    value=full_page["source"] or ""
                )

                edited_notes = st.text_area(
                    "Research notes",
                    value=full_page["notes"] or ""
                )

                submitted = st.form_submit_button(
                    "Save changes",
                    type="primary"
                )

                if submitted:

                    if not edited_title.strip():
                        st.warning("Page title cannot be empty.")

                    elif not edited_transcription.strip():
                        st.warning("Transcription cannot be empty.")

                    else:
                        update_liber_primus_page(
                            item["id"],
                            edited_title.strip(),
                            edited_transcription,
                            edited_source.strip(),
                            edited_notes.strip()
                        )

                        st.success("Page updated successfully!")
                        st.rerun()

            st.caption(
                f"Created: {full_page['created_at']}"
            )

            st.download_button(
                label="Download transcription (.txt)",
                data=full_page["transcription"],
                file_name=f"{item['page_code']}.txt",
                mime="text/plain",
                key=f"download_page_{item['id']}"
            )

            st.caption(
                f"Last updated: {full_page['updated_at']}"
            )

            with st.expander("Version History"):

                versions = get_page_versions(item["id"])

                if not versions:
                    st.info("No previous versions saved yet.")

                else:
                    st.write(
                        f"Total saved versions: {len(versions)}"
                    )

                    for version in versions:
                        st.markdown(
                            f"**Version {version['version_number']}**"
                        )

                        st.caption(
                            f"Saved: {version['created_at']}"
                        )

                        st.write("Title:", version["title"])

                        st.text_area(
                            "Previous transcription",
                            value=version["transcription"],
                            height=120,
                            disabled=True,
                            key=f"version_text_{version['id']}"
                        )

                        st.write(
                            "Source:",
                            version["source"] or "Not specified"
                        )

                        st.write(
                            "Notes:",
                            version["notes"] or "No notes"
                        )

                        st.divider()

            st.divider()

            confirm_delete = st.checkbox(
                "I want to delete this page",
                key=f"confirm_delete_{item['id']}"
            )

            if st.button(
                "Delete page",
                key=f"delete_page_{item['id']}",
                disabled=not confirm_delete
            ):
                result = delete_liber_primus_page(item["id"])

                if result["deleted"]:
                    st.success("Page deleted successfully!")
                    st.rerun()

                elif result["reason"] == "linked_analyses":
                    st.error(
                        f"Cannot delete this page: "
                        f"{result['count']} saved analysis/analyses "
                        "are linked to it."
                    )

                else:
                    st.warning("Page was not found.")
