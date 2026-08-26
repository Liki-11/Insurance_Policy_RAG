# 🛡️ Insurance Policy 'Fine-Print' Assistant

**[🔴 Live App Demo](Insert your Streamlit Cloud Link here)** | **[💻 GitHub Repository](Insert your GitHub Link here)**

An advanced AI-powered Retrieval-Augmented Generation (RAG) application designed to instantly analyze complex insurance policies, contracts, and legal PDFs. This tool empowers users to uncover hidden clauses, coverages, deductibles, and exclusions using natural language.

## ✨ Key Features

* **Ultra-Fast Inference:** Powered by the Groq API and open-source LLMs (`gpt-oss-20b`) to stream answers word-by-word instantly.
* **Advanced RAG Architecture:** Utilizes local in-memory ChromaDB vector storage for secure, rapid document querying.
* **Cross-Encoder Re-ranking:** Implements a two-stage retrieval pipeline to eliminate "distractor" text and vastly improve factual accuracy.
* **Automatic Summarization:** Instantly generates a structured breakdown of Core Coverages, Exclusions, and Limits upon document upload.
* **Verifiable Citations:** Combats AI hallucinations by displaying exact page numbers and raw text clauses for every claim made by the assistant.
* **Conversational Memory:** Remembers chat history for contextual, natural follow-up questions.

## 🛠️ Technology Stack

* **Frontend & State Management:** Streamlit
* **Orchestration:** LangChain
* **Embeddings:** HuggingFace (`all-MiniLM-L6-v2`)
* **Re-ranker:** Sentence-Transformers (`ms-marco-MiniLM-L-6-v2`)
* **LLM Engine:** Groq API 

## 🚀 Quick Start (Run Locally)

1. Clone this repository and navigate to the project folder.
2. Create and activate a Python virtual environment.
3. Install the required dependencies using `pip install -r requirements.txt`.
4. Create a `.streamlit/secrets.toml` file and add your Groq API key as `GROQ_API_KEY = "your_key"`.
5. Launch the application by running `streamlit run app.py`.
