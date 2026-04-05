# 📚 AI Study Assistant (Voice + RAG + Quiz + Llama3)

An AI-powered study assistant that enables users to interact with their documents using **voice and text**, powered by **Retrieval-Augmented Generation (RAG)** and a **local LLM (Llama3 via Ollama)**.

---

## 🚀 Features

- 📄 Upload and process multiple PDFs
- 💬 Ask questions based on your documents (RAG)
- 🎤 Voice input (Speech-to-Text)
- 🔊 Voice output (Text-to-Speech)
- 🧠 Quiz generation from study material
- 📊 Resume analysis & interview question generation
- 🔍 Smart retrieval using FAISS (MMR search)
- ⚡ Works locally (No API cost)

---

## 🧠 How It Works


PDF → Chunking → FAISS Vector Store
User Query (Text/Voice) → Retriever → Llama3 (Ollama) → Answer
Quiz → Generated from context using LLM


---

## 🛠️ Tech Stack

- **Frontend:** Streamlit  
- **LLM:** Llama3 (Ollama)  
- **Embeddings:** HuggingFace (MiniLM)  
- **Vector DB:** FAISS  
- **Framework:** LangChain  
- **Voice:** SpeechRecognition, sounddevice, pyttsx3  
- **Language:** Python  

---

## 📂 Project Structure


ai-study-assistant/
│── app.py
│── requirements.txt
│── vectorstore/
│── temp_docs/


---

## ⚙️ Installation

### 1. Clone the repository

bash
git clone https://github.com/YOUR_USERNAME/ai-study-assistant.git
cd ai-study-assistant
2. Create virtual environment
python -m venv venv
venv\Scripts\activate
3. Install dependencies

pip install -r requirements.txt
4. Install and run Ollama

Download: https://ollama.com

ollama run llama3
▶️ Run the App

streamlit run app.py
