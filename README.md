# 📚 AURA - Augmented Reading Agent

AURA is an intelligent book recommendation system powered by RAG (Retrieval-Augmented Generation) technology. It uses LangChain, Google's Gemini AI, and ChromaDB to provide personalized book recommendations from the Book-Crossing dataset.

## ✨ Features

- **AI-Powered Recommendations**: Uses Google's Gemini 2.5 Flash model for intelligent suggestions
- **Semantic Search**: ChromaDB vector store enables context-aware book discovery
- **Interactive Chat Interface**: Streamlit-based conversational UI
- **Large Dataset**: Processes 5,000+ books from the Kaggle Book-Crossing dataset
- **Personalized Results**: Understands natural language queries for tailored recommendations

## 🚀 Tech Stack

- **LangChain** - RAG framework and orchestration
- **Google Gemini API** - LLM and embeddings (text-embedding-004, gemini-2.5-flash)
- **ChromaDB** - Vector database for semantic search
- **Streamlit** - Interactive web interface
- **Pandas** - Data processing
- **Kaggle API** - Dataset retrieval

## 📋 Prerequisites

- Python 3.8+
- Google Gemini API key ([Get it here](https://makersuite.google.com/app/apikey))
- Kaggle account and API credentials

## 🛠️ Installation

1. **Clone the repository**
```bash
git clone https://github.com/Sanskriti-Saran/AURA.git
cd AURA
```

2. **Create and activate virtual environment**
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# Linux/Mac
source venv/bin/activate
```

3. **Install dependencies**
```bash
pip install streamlit langchain langchain-google-genai langchain-community chromadb pandas python-dotenv kagglehub
```

4. **Set up environment variables**

Create a `.env` file in the root directory:
```env
GOOGLE_API_KEY=your_gemini_api_key_here
```

## 📊 Data Ingestion

Before running the app, you need to download and process the book dataset:

```bash
python ingest_data.py
```

This script will:
- Download the Book-Crossing dataset from Kaggle
- Process 5,000 books (limited for testing)
- Generate embeddings using Gemini
- Store vectors in ChromaDB

**Note**: This process may take several minutes depending on your internet speed and system.

## 🎯 Usage

1. **Run the Streamlit app**
```bash
streamlit run app.py
```

2. **Open your browser** at `http://localhost:8501`

3. **Ask for recommendations**, for example:
   - "I want a book by a female author"
   - "Recommend me a classic novel"
   - "Looking for a mystery thriller"
   - "Books similar to Harry Potter"

## 📁 Project Structure

```
AURA/
├── app.py              # Streamlit web application
├── ingest_data.py      # Data ingestion and vector store creation
├── .env                # Environment variables (not tracked)
├── .gitignore          # Git ignore rules
├── README.md           # Project documentation
├── chroma_db/          # ChromaDB vector store (generated)
└── venv/               # Virtual environment (not tracked)
```

## 🔧 Configuration

- **Embedding Model**: `text-embedding-004` (Google)
- **LLM Model**: `gemini-2.5-flash`
- **Vector DB**: ChromaDB with persistent storage
- **Retrieval**: Top 3 most relevant books (k=3)
- **Temperature**: 0.1 (focused, deterministic responses)

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📝 License

This project is open source and available under the [MIT License](LICENSE).

## 🙏 Acknowledgments

- Book-Crossing dataset from [Kaggle](https://www.kaggle.com/datasets/arashnic/book-recommendation-dataset)
- Google Gemini API for embeddings and generation
- LangChain framework for RAG implementation
- Streamlit for the beautiful UI

## 📧 Contact

Sanskriti Saran - [GitHub](https://github.com/Sanskriti-Saran)

Project Link: [https://github.com/Sanskriti-Saran/AURA](https://github.com/Sanskriti-Saran/AURA)

---

**Made with ❤️ for book lovers everywhere**
