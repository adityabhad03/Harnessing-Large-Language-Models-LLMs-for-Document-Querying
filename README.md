# RAG PDF Q&A System

A Retrieval-Augmented Generation (RAG) system that allows users to chat with their PDF documents using Google Gemini and LangChain.

## Features
- Upload PDF documents.
- Ask questions about the content.
- Get context-aware answers.
- Monitoring with LangSmith.

## Setup
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Create a `.env` file from `.env.example` and add your API keys.
3. Run the app:
   ```bash
   streamlit run app.py
   ```
