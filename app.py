import os
import streamlit as st
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

load_dotenv()
os.environ["GOOGLE_API_KEY"] = os.getenv("GOOGLE_API_KEY")

VECTOR_DB_DIR = "chroma_db"
EMBEDDING_MODEL = "text-embedding-004"
GENERATIVE_MODEL = "gemini-2.5-flash"

@st.cache_resource
def setup_rag_chain():
    """Initializes the LLM, Embeddings, Retriever, and RAG Chain."""
    embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)
    
    try:

        vectorstore = Chroma(persist_directory=VECTOR_DB_DIR, embedding_function=embeddings)
    except Exception as e:
        st.error(f"Error loading ChromaDB. Did you run ingest_data.py? Details: {e}")
        return None
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    llm = ChatGoogleGenerativeAI(model=GENERATIVE_MODEL, temperature=0.1)
    template = """
    You are an expert Augmented Reading Agent (AUA). Your goal is to provide a highly 
    personalized and enthusiastic book recommendation.
    Use ONLY the following retrieved book information (Context) to form your answer. 
    Do not recommend any other book or mention books not in the context.

    User Query: {question}

    Context: 
    {context}

    Based on the context, recommend the most suitable book(s) and explain *why* it is a good fit for the User Query.
    """
    prompt = ChatPromptTemplate.from_template(template)
    rag_chain = (
        {"context": retriever, "question": RunnablePassthrough()} 
        | prompt
        | llm
        | StrOutputParser()
    )
    return rag_chain

st.title("📚 AURA: Augmented Reading Agent (RAG)")
st.caption("Powered by LangChain, Gemini API, and your local Book-Crossing dataset.")

rag_chain = setup_rag_chain()

if rag_chain:
    if "messages" not in st.session_state:
        st.session_state.messages = []
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    if prompt := st.chat_input("I want a recommendation for a book by a female author or a classic..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            with st.spinner("AURA is searching your book catalog and generating a recommendation..."):
                try:
                    response = rag_chain.invoke(prompt) 
                    st.markdown(response)
                except Exception as e:
                    st.error(f"An error occurred during generation: {e}")
                    response = "Sorry, I couldn't process that request."
        st.session_state.messages.append({"role": "assistant", "content": response})