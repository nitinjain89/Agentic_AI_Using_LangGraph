from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite import SqliteSaver
from langchain_groq import ChatGroq
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_ollama import OllamaEmbeddings
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, BaseMessage
from langchain_tavily import TavilySearch
from langchain_community.document_loaders import PyPDFLoader
from langchain_classic.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langgraph.prebuilt import ToolNode, tools_condition
from typing import TypedDict, Annotated
from dotenv import load_dotenv
from langgraph.graph.message import add_messages
import sqlite3
import requests
import os
import hashlib

load_dotenv()

# ---------------------------------------
# LLM 
# ---------------------------------------

llm = ChatGroq(model='qwen/qwen3.8-27b', max_tokens=5000)
# embedding_model = GoogleGenerativeAIEmbeddings(model='gemini-embedding-001')
embedding_model = OllamaEmbeddings(model='embeddinggemma-2:270m')

# ---------------------------------------
# PDF RAG Cache and helper function
# ---------------------------------------
_PDF_CACHE = {
    'key': None,
    'retriever': None,
    'source_name': None
}

def _get_pdf_cache_key(pdf_path: str) -> str:
    hasher = hashlib.sha256()
    with open(pdf_path, 'rb') as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hasher.update(chunk)
    return f"{os.path.abspath(pdf_path)}::{hasher.hexdigest()}"

def load_pdf_for_rag(pdf_path: str) -> str:
    """
    After saving new pdf file, call this function.
    If pdf file is same, load/split/embed will not be done again
    """
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF file not found - {pdf_path}")

    cache_key = _get_pdf_cache_key(pdf_path)

    # Cache hit: same pdf will not process again
    if _PDF_CACHE["key"] == cache_key and _PDF_CACHE["retriever"] is not None:
        return f"Already loaded (skipped re-embedding): {os.path.basename(pdf_path)}"

    # if new pdf is loaded
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(documents)

    vectorstore = FAISS.from_documents(chunks, embedding_model)
    retriever = vectorstore.as_retriever(search_type='similarity', search_kwargs={'k':4})

    _PDF_CACHE["key"] = cache_key
    _PDF_CACHE["retriever"] = retriever
    _PDF_CACHE["source_name"] = os.path.basename(pdf_path)

    return f"Loaded '{os.path.basename(pdf_path)}' ({len(chunks)} chunks indexed)."


# -------------------------------------------
# Tools 
# -------------------------------------------
@tool
def get_stock_price(symbol: str) -> dict:
    """
    Fetch latest stock price for a given symbol (e.g. - 'AAPL', 'TSLA')
    using alpha vantage with api key in the url
    """

    url = f"https://www.alphavantage.co/query?function=GLOBAL_QUOTE&symbol={symbol}&apikey=25CZL2F15ZNJ7GXA"

    r = requests.get(url)

    return r.json()

search_tool = TavilySearch()

@tool
def multiply_tool(a: int, b: int) -> int:
    """
    This function multiply two numbers and return product as output
    """
    return a*b

@tool
def get_weather_data(city: str) -> str:
    """
    This function fetches the current weather data for a given city
    """
    url = f"https://api.apilayer.net/weatherstack/current?access_key=3e306cb4e5628efc55c4a95eaa35a901&query={city}"
    response = requests.get(url)

    return response.json()

# RAG tool jo cached retriever se relevant chunks fetch karega
@tool
def search_pdf_tool(query: str) -> str:
    """
    Search and retrieve relevant information from the currently uploaded PDF document.
    Use this tool whenever the user asks questions about the uploaded PDF.
    """
    retriever = _PDF_CACHE["retriever"]
    if retriever is None:
        return "No PDF has been uploaded yet. Please ask the user to upload a PDF first."

    docs = retriever.invoke(query)
    if not docs:
        return "No relevant content found in the uploaded PDF for this query."
    return "/n/n--/n/n".join(
        f"[Page {doc.metadata.get('page', 'N/A')}] {doc.page_content}" for doc in docs
    )

tools = [search_tool, get_stock_price, get_weather_data, multiply_tool, search_pdf_tool]
# tools = [search_pdf_tool]
llm_with_tools = llm.bind_tools(tools)

# -------------------------------------------
# State 
# -------------------------------------------
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

# -------------------------------------------
# define functions 
# -------------------------------------------
def chat_node(state: ChatState):
    messages = state['messages']
    response = llm_with_tools.invoke(messages)
    return {'messages': [response]}

tool_node = ToolNode(tools)

# -------------------------------------------
# define graph 
# -------------------------------------------
graph = StateGraph(ChatState)
graph.add_node('chat_node', chat_node)
graph.add_node('tools', tool_node)

graph.add_edge(START, 'chat_node')
graph.add_conditional_edges('chat_node', tools_condition)
graph.add_edge('tools','chat_node')

# Create SQLite connection and initialize checkpointer
conn = sqlite3.connect(database='chatbot.db', check_same_thread=False)
checkpointer = SqliteSaver(conn=conn)

chatbot = graph.compile(checkpointer=checkpointer)

# CONFIG = {'configurable': {'thread_id':'thread-1'}}

def retrieve_all_threads():
    all_threads = set()
    for checkpoint in checkpointer.list(None):
        all_threads.add(checkpoint.config['configurable']['thread_id'])

    return list(all_threads)
