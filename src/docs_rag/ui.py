"""Gradio UI: a chat page (with an optional document filter) and an upload page.

Embed on any website with one tag (Gradio's web component):
  <script type="module" src="https://gradio.s3-us-west-2.amazonaws.com/6.31.0/gradio.js"></script>
  <gradio-app src="https://YOUR-HOST/ui"></gradio-app>
"""

from pathlib import Path

import gradio as gr
from qdrant_client import QdrantClient

from docs_rag.config import settings
from docs_rag.ingest import ingest_file


def list_docs(client: QdrantClient) -> list[str]:
    if not client.collection_exists(settings.collection):
        return []
    return sorted(
        f.value for f in client.facet(settings.collection, key="doc_name", limit=10_000).hits
    )


def format_answer(a) -> str:
    if a.refused:
        return a.text
    refs = "\n".join(
        f"[{c.n}] **{c.doc_name}**"
        + (f", p. {', '.join(map(str, c.pages))}" if c.pages else "")  # Markdown has no pages
        + f": “{c.quote}”"
        for c in a.citations
    )
    return f"{a.text}\n\n{refs}"


def build_ui(client: QdrantClient, ask, valid_key, allow_upload: bool) -> gr.Blocks:
    """ask(question, documents, key) -> text and valid_key(key) -> id|None come from the API,
    so the page obeys the same key, limit, spend and logging rules as the HTTP routes."""
    with gr.Blocks(title="Chat with your documents") as ui:
        gr.Markdown(
            "## Chat with your documents\nAnswers cite the page they come from, "
            "and say so when the documents don't contain the answer."
        )
        key = gr.Textbox(type="password", label="Access key")
        with gr.Tab("Chat"):
            docs = gr.Dropdown(
                choices=list_docs(client), multiselect=True, label="Limit to documents (optional)"
            )
            chat = gr.Chatbot(height=480)
            box = gr.Textbox(
                placeholder="e.g. What was Verizon's total debt at the end of 2022?",
                label="Question",
            )

            def respond(question, history, selected, access_key):
                reply = ask(question, selected or None, access_key)
                history = history + [
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": reply},
                ]
                return "", history

            box.submit(respond, [box, chat, docs, key], [box, chat])

        if allow_upload:  # the tab exists only when RAG_ENABLE_INGEST=1
            with gr.Tab("Upload"):
                upload = gr.File(file_types=[".pdf", ".docx", ".md"], label="Add a document")
                status = gr.Markdown()

                def add(file, access_key):
                    if valid_key(access_key) is None:
                        return "Enter a valid access key to upload.", gr.update()
                    n = ingest_file(client, Path(file))
                    return (
                        f"Added **{Path(file).stem}** ({n} chunks).",
                        gr.update(choices=list_docs(client)),
                    )

                upload.upload(add, [upload, key], [status, docs])
    return ui
