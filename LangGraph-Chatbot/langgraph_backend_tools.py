from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite import SqliteSaver
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, BaseMessage
from langchain_tavily import TavilySearch
from langgraph.prebuilt import ToolNode, tools_condition
from typing import TypedDict, Annotated
from dotenv import load_dotenv
from langgraph.graph.message import add_messages
import sqlite3
import requests

load_dotenv()

# ---------------------------------------
# LLM 
# ---------------------------------------

llm = ChatGroq(model='qwen/qwen3.8-27b', max_tokens=5000)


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

tools = [search_tool, get_stock_price, get_weather_data, multiply_tool]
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
