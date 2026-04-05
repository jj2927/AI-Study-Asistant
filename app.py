import os
import streamlit as st
import requests
import sounddevice as sd
import numpy as np
import speech_recognition as sr
import scipy.io.wavfile as wav
import pyttsx3

# ================== PAGE ==================
st.set_page_config(page_title="AI Study Assistant", layout="wide")
st.title("📚 AI Study Assistant (Voice + RAG + Quiz + Llama3)")
# ================== SESSION ==================
if "db" not in st.session_state:
    st.session_state.db = None

if "messages" not in st.session_state:
    st.session_state.messages = []

# ================== VOICE INPUT ==================
def speech_to_text():
    fs = 16000
    duration = 5

    st.info("🎤 Recording... Speak now")

    recording = sd.rec(int(duration * fs), samplerate=fs, channels=1, dtype='float32')
    sd.wait()

    # 🔥 Convert to int16 (IMPORTANT FIX)
    recording_int16 = np.int16(recording * 32767)

    wav.write("temp_audio.wav", fs, recording_int16)

    r = sr.Recognizer()

    try:
        with sr.AudioFile("temp_audio.wav") as source:
            audio = r.record(source)

        text = r.recognize_google(audio)
        return text

    except Exception as e:
        return f"Error: {str(e)}"
# ================== TEXT TO SPEECH ==================
def text_to_speech(text):
    engine = pyttsx3.init()
    engine.say(text)
    engine.runAndWait()

# ================== OLLAMA ==================
def ask_llm(prompt):
    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "llama3",
            "prompt": prompt,
            "stream": False
        }
    )
    return response.json()["response"]

# ================== QUIZ GENERATOR ==================
def generate_quiz(context):
    prompt = f"""
You are an AI tutor.

Generate 5 multiple choice questions (MCQs).

Rules:
- 4 options (A, B, C, D)
- Mark correct answer
- Keep questions simple

Context:
{context}
"""
    return ask_llm(prompt)

# ================== UPLOAD ==================
uploaded_files = st.file_uploader(
    "Upload PDFs", type="pdf", accept_multiple_files=True
)

if st.button("📄 Process PDFs"):
    from langchain_community.document_loaders import PyPDFLoader
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from langchain_community.embeddings import HuggingFaceEmbeddings
    from langchain_community.vectorstores import FAISS

    docs = []
    os.makedirs("temp_docs", exist_ok=True)

    for file in uploaded_files:
        path = f"temp_docs/{file.name}"
        with open(path, "wb") as f:
            f.write(file.getbuffer())

        loader = PyPDFLoader(path)
        docs.extend(loader.load())

    splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
    docs = splitter.split_documents(docs)

    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    db = FAISS.from_documents(docs, embeddings)
    db.save_local("vectorstore")

    st.session_state.db = db
    st.success("✅ PDFs processed!")

# ================== LOAD DB ==================
if st.session_state.db is None and os.path.exists("vectorstore"):
    from langchain_community.vectorstores import FAISS
    from langchain_community.embeddings import HuggingFaceEmbeddings

    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    st.session_state.db = FAISS.load_local(
        "vectorstore",
        embeddings,
        allow_dangerous_deserialization=True
    )

# ================== CHAT ==================
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ================== INPUT ==================
col1, col2 = st.columns([4, 1])

with col1:
    query = st.chat_input("Ask your question...")

with col2:
    if st.button("🎤"):
        query = speech_to_text()
        st.write("You said:", query)

# ================== ANSWER ==================
if query:
    st.session_state.messages.append({"role": "user", "content": query})

    with st.chat_message("user"):
        st.markdown(query)

    if st.session_state.db is None:
        st.warning("Upload PDFs first.")
    else:
        retriever = st.session_state.db.as_retriever(
            search_type="mmr",
            search_kwargs={"k": 3, "fetch_k": 10}
        )

        docs = retriever.invoke(query)
        context = "\n".join([d.page_content for d in docs])

        prompt = f"""
You are a study assistant.

Answer only from context.
If not found say "Not in document".

Context:
{context}

Question:
{query}
"""

        response = ask_llm(prompt)

        st.session_state.messages.append({"role": "assistant", "content": response})

        with st.chat_message("assistant"):
            st.markdown(response)

        text_to_speech(response)

# ================== QUIZ BUTTON ==================
st.sidebar.markdown("---")

if st.sidebar.button("🧠 Generate Quiz"):
    if st.session_state.db is None:
        st.warning("Upload PDFs first.")
    else:
        retriever = st.session_state.db.as_retriever(search_kwargs={"k": 5})
        docs = retriever.invoke("important concepts")

        context = "\n".join([d.page_content for d in docs])

        quiz = generate_quiz(context)

        st.subheader("📝 Quiz")
        st.write(quiz)