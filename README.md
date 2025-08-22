# RAG Application: PDF Document Analysis

This is a Retrieval-Augmented Generation (RAG) application that processes PDF documents and enables intelligent question-answering using vector embeddings and large language models.

## What This Application Does

This RAG application analyzes "The Illusion of Thinking" PDF document and provides intelligent responses to questions about its content. The application follows a comprehensive RAG pipeline:

### RAG Flow

1. **PDF Loading**: Loads the PDF document using [`PyPDFLoader`](main.py) from LangChain
2. **Text Chunking**: Splits the document into manageable chunks using [`RecursiveCharacterTextSplitter`](main.py) with:
   - Chunk size: 1000 characters
   - Overlap: 50 characters
3. **Embedding Generation**: Creates vector embeddings using Google's Generative AI embedding model (`models/embedding-001`)
4. **Vector Storage**: Stores embeddings in a Chroma vector database for efficient similarity search
5. **Context Retrieval**: Performs similarity search to find the most relevant document chunks (k=7)
6. **Response Generation**: Uses Claude Sonnet 4 to generate responses based on the retrieved context

### Architecture

```
PDF Document → Text Chunks → Embeddings → Vector DB → Similarity Search → Context → LLM → Response
```

## Features

- **PDF Processing**: Automatically extracts and processes content from PDF documents
- **Vector Search**: Efficient similarity search using Chroma vector database
- **Google Embeddings**: Utilizes Google's Generative AI embedding model for high-quality vector representations
- **Claude Integration**: Leverages Anthropic's Claude Sonnet 4 for intelligent response generation
- **Persistent Storage**: Maintains vector database in local directory for reuse

## Prerequisites

- Python 3.8+
- UV package manager
- Environment variables configured in `.env` file:
  - Google AI API key for embeddings
  - Anthropic API key for Claude

## How to Run

1. **Install dependencies**:
   ```bash
   uv sync
   ```

2. **Set up environment variables**:
   Create a `.env` file with your API keys:
   ```
   GOOGLE_API_KEY=your_google_api_key
   ANTHROPIC_API_KEY=your_anthropic_api_key
   ```

3. **Place your PDF**:
   Ensure `the-illusion-of-thinking.pdf` is in the project root directory

4. **Execute the application**:
   ```bash
   python main.py
   ```

## Output

The application will:
- Print the number of document pages and text chunks
- Display similarity search results
- Generate and print the AI response
- Save the query and context to [`output.txt`](output.txt)

## Project Structure

```
├── main.py                    # Main application file
├── the-illusion-of-thinking.pdf  # Source PDF document
├── output.txt                 # Generated output
├── chroma_langchain_db/       # Vector database storage
├── .env                       # Environment variables
├── pyproject.toml             # Project configuration
└── README.md                  # This file
```

## Technology Stack

- **LangChain**: Framework for building LLM applications
- **Chroma**: Vector database for embeddings storage
- **Google Generative AI**: Embedding generation
- **Anthropic Claude**: Large language model for response generation
- **PyPDF**: PDF document processing