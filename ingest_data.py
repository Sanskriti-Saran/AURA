import os
import pandas as pd
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
import kagglehub

load_dotenv()
os.environ["GOOGLE_API_KEY"] = os.getenv("GOOGLE_API_KEY")

DATA_PATH = "Books.csv"
VECTOR_DB_DIR = "chroma_db"
EMBEDDING_MODEL = "text-embedding-004" 

def load_and_process_data():
    """Downloads Kaggle data, loads the Books.csv, and creates LangChain Documents."""
    try:
        print("1. Downloading Kaggle dataset...")
        download_path = kagglehub.dataset_download("arashnic/book-recommendation-dataset")
        books_file_path = os.path.join(download_path, DATA_PATH)
        df = pd.read_csv(books_file_path, encoding='iso-8859-1', on_bad_lines='skip', low_memory=False)
        df = df[['ISBN', 'Book-Title', 'Book-Author', 'Publisher']]
        df.drop_duplicates(subset=['Book-Title'], inplace=True)
        df.dropna(inplace=True)
        df = df.head(5000)
        print(f"⚠️  Limited to {len(df)} books for testing")
        
        df['text_content'] = "Title: " + df['Book-Title'] + " | Author: " + df['Book-Author'] + " | Publisher: " + df['Publisher']

        print(f"Loaded and cleaned {len(df)} unique books.")
        documents = [
            Document(
                page_content=row['text_content'],
                metadata={
                    'title': row['Book-Title'],
                    'author': row['Book-Author'],
                    'isbn': row['ISBN']
                }
            )
            for index, row in df.iterrows()
        ]
        return documents
    except Exception as e:
        print(f"❌ Error loading data: {e}")
        raise

def create_and_store_embeddings(documents, batch_size=500):
    """Creates embeddings and stores them in ChromaDB with progress tracking."""
    try:
        print("2. Initializing Gemini Embeddings and ChromaDB...")
        embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)
        
        total_batches = (len(documents) + batch_size - 1) // batch_size
        print(f"3. Processing {len(documents)} documents in {total_batches} batches...")
        
        vectorstore = None
        for i in range(0, len(documents), batch_size):
            batch = documents[i:i + batch_size]
            batch_num = i // batch_size + 1
            print(f"   Batch {batch_num}/{total_batches} ({len(batch)} docs)...", end=" ", flush=True)
            
            if vectorstore is None:
                vectorstore = Chroma.from_documents(
                    documents=batch,
                    embedding=embeddings,
                    persist_directory=VECTOR_DB_DIR
                )
            else:
                vectorstore.add_documents(batch)
            
            print("✓")
        
        print("✅ Ingestion complete! Vector store saved.")
    except Exception as e:
        print(f"❌ Error during embedding creation: {e}")
        raise

if __name__ == "__main__":
    book_documents = load_and_process_data()
    create_and_store_embeddings(book_documents)