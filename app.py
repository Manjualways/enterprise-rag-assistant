import streamlit as st
import tempfile
from dotenv import load_dotenv

from src.loader import load_pdf
from src.chunker import split_docs
from src.embeddings import get_embeddings
from src.vector_store import create_vectorstore
from src.retriever import get_retriever
from src.rag_chain import build_chain

load_dotenv()


def run_chain(chain, query):
    if hasattr(chain, "invoke"):
        answer = chain.invoke(
            {
                "question": query
            }
        )

        if isinstance(answer, dict):
            return answer

        return {
            "answer": answer,
            "sources": []
        }

    return chain(query)


st.set_page_config(
    page_title="Enterprise RAG Assistant",
    page_icon="📄",
    layout="wide"
)

st.title("📄 Enterprise RAG Assistant")
st.markdown(
    "Upload a PDF and ask questions about its content."
)

if "messages" not in st.session_state:
    st.session_state.messages = []

if "chain" not in st.session_state:
    st.session_state.chain = None

uploaded_file = st.file_uploader(
    "Upload PDF",
    type=["pdf"]
)

if uploaded_file:

    if st.session_state.chain is None:

        try:

            with st.spinner("Processing PDF..."):

                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".pdf"
                ) as tmp:

                    tmp.write(uploaded_file.read())
                    pdf_path = tmp.name

                docs = load_pdf(pdf_path)

                chunks = split_docs(docs)

                if not chunks:
                    st.error(
                        "No text found in PDF."
                    )
                    st.stop()

                embeddings = get_embeddings()

                vectorstore = create_vectorstore(
                    chunks,
                    embeddings
                )

                retriever = get_retriever(
                    vectorstore
                )

                st.session_state.chain = build_chain(
                    retriever
                )

            st.success(
                "PDF processed successfully!"
            )

        except Exception as exc:

            st.error(
                f"Error processing PDF: {exc}"
            )
            st.stop()

    # Display chat history
    for msg in st.session_state.messages:

        with st.chat_message(
            msg["role"]
        ):
            st.markdown(
                msg["content"]
            )

    # Chat input
    query = st.chat_input(
        "Ask a question about the document"
    )

    if query:

        st.session_state.messages.append(
            {
                "role": "user",
                "content": query
            }
        )

        with st.chat_message("user"):
            st.markdown(query)

        try:

            with st.spinner(
                "Generating answer..."
            ):

                result = run_chain(
                    st.session_state.chain,
                    query
                )

                answer = result["answer"]

                sources = result["sources"]

            with st.chat_message(
                "assistant"
            ):

                st.markdown(answer)

                if sources:

                    st.markdown(
                        "### Sources"
                    )

                    for i, doc in enumerate(
                        sources
                    ):

                        page = doc.metadata.get(
                            "page",
                            "Unknown"
                        )

                        with st.expander(
                            f"Source {i+1} | Page {page}"
                        ):

                            st.write(
                                doc.page_content[:1000]
                            )

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer
                }
            )

        except Exception as exc:

            st.error(
                f"Could not generate answer: {exc}"
            )
