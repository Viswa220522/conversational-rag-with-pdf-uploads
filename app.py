# =========================================================
# Conversational RAG with PDF Uploads + Chat History
# =========================================================

import os
import streamlit as st
from dotenv import load_dotenv

from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory

from langchain_groq import ChatGroq
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader

# =========================================================
# Environment
# =========================================================

load_dotenv()
os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")

embeddings = OpenAIEmbeddings(
    model="text-embedding-3-large"
)

# =========================================================
# Streamlit UI
# =========================================================

st.set_page_config(page_title="Conversational RAG with PDFs")
st.title("📄 Conversational RAG with PDF Uploads")

groq_api_key = st.text_input("Enter your Groq API key", type="password")
if not groq_api_key:
    st.stop()

llm = ChatGroq(
    groq_api_key=groq_api_key,
    model_name="openai/gpt-oss-120b"
)

session_id = st.text_input("Session ID", value="default_session")

# =========================================================
# Chat history
# =========================================================

if "store" not in st.session_state:
    st.session_state.store = {}

def get_session_history(session_id: str) -> BaseChatMessageHistory:
    if session_id not in st.session_state.store:
        st.session_state.store[session_id] = ChatMessageHistory()
    return st.session_state.store[session_id]

# =========================================================
# PDF Upload
# =========================================================

uploaded_files = st.file_uploader(
    "Upload PDF files",
    type="pdf",
    accept_multiple_files=True
)

if uploaded_files:
    docs = []
    for file in uploaded_files:
        with open("temp.pdf", "wb") as f:
            f.write(file.getvalue())
        docs.extend(PyPDFLoader("temp.pdf").load())

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=5000,
        chunk_overlap=500
    )
    splits = splitter.split_documents(docs)

    vectorstore = Chroma.from_documents(
        documents=splits,
        embedding=embeddings,
        collection_name="rag_openai_3072"
    )

    retriever = vectorstore.as_retriever()

    # =====================================================
    # Prompt
    # =====================================================

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system",
             "You are a helpful assistant. Use the context below to answer "
             "the question. If you do not know the answer, say you don't know.\n\n"
             "{context}"),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}")
        ]
    )

    # =====================================================
    # RAG Chain
    # =====================================================

    rag_chain = (
        {
            "context": lambda x: retriever.invoke(x["input"]),
            "input": lambda x: x["input"],
            "chat_history": lambda x: x["chat_history"],
        }
        | prompt
        | llm
    )

    conversational_rag_chain = RunnableWithMessageHistory(
        rag_chain,
        get_session_history,
        input_messages_key="input",
        history_messages_key="chat_history",
    )

    # =====================================================
    # Chat UI
    # =====================================================

    user_input = st.text_input("Ask a question")

    if user_input:
        response = conversational_rag_chain.invoke(
            {"input": user_input},
            config={"configurable": {"session_id": session_id}},
        )

        st.success("Assistant")
        st.write(response.content)

        with st.expander("Chat History"):
            st.write(get_session_history(session_id).messages)
