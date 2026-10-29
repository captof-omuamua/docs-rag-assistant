"""Gradio UI: a chat page (with an optional document filter) and an upload page.

Embed on any website with one tag (Gradio's web component):
  <script type="module" src="https://gradio.s3-us-west-2.amazonaws.com/6.31.0/gradio.js"></script>
  <gradio-app src="https://YOUR-HOST/ui"></gradio-app>
"""

from pathlib import Path

import gradio as gr
from qdrant_client import QdrantClient

from docs_rag.answer import answer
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


def build_ui(client: QdrantClient) -> gr.Blocks:
    with gr.Blocks(title="Chat with your documents") as ui:
        gr.Markdown(
            "## Chat with your documents\nAnswers cite the page they come from, "
            "and say so when the documents don't contain the answer."
        )
        with gr.Tab("Chat"):
            docs = gr.Dropdown(
                choices=list_docs(client), multiselect=True, label="Limit to documents (optional)"
            )
            chat = gr.Chatbot(height=480)
            box = gr.Textbox(
                placeholder="e.g. What was 3M's capital expenditure in FY2018?", label="Question"
            )

            def respond(question, history, selected):
                a = answer(
                    question,
                    client,
                    include_docs=selected or None,
                    threshold=settings.threshold,
                    strategy=settings.strategy,
                )
                history = history + [
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": format_answer(a)},
                ]
                return "", history

            box.submit(respond, [box, chat, docs], [box, chat])

        with gr.Tab("Upload"):
            upload = gr.File(file_types=[".pdf", ".docx", ".md"], label="Add a document")
            status = gr.Markdown()

            def add(file):
                n = ingest_file(client, Path(file))
                return (
                    f"Added **{Path(file).stem}** ({n} chunks).",
                    gr.update(choices=list_docs(client)),
                )

            upload.upload(add, upload, [status, docs])
    return ui
