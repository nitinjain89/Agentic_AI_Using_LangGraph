
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, BaseMessage
from langchain_tavily import TavilySearch
from langgraph.prebuilt import ToolNode, tools_condition
from typing import TypedDict, Annotated
from dotenv import load_dotenv
from langgraph.graph.message import add_messages
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_ollama import ChatOllama

import sqlite3
import requests
import asyncio

load_dotenv()

# ---------------------------------------
# LLM
# ---------------------------------------

llm = ChatGroq(model='qwen/qwen3.8-27b', max_tokens=5000)
# llm = ChatOllama(model='qwen3.5:0.8b')


# -------------------------------------------
# Existing Tools
# -------------------------------------------

@tool
def get_stock_price(symbol: str) -> dict:
    """
    Fetch latest stock price for a given symbol
    using Alpha Vantage.
    """

    url = f"https://www.alphavantage.co/query?function=GLOBAL_QUOTE&symbol={symbol}&apikey=YOUR_API_KEY"

    r = requests.get(url)

    return r.json()


search_tool = TavilySearch()


@tool
def multiply_tool(a: int, b: int) -> int:
    """
    This function multiplies two numbers and returns product.
    """
    return a * b


@tool
def get_weather_data(city: str) -> str:
    """
    This function fetches current weather data for a given city.
    """
    url = f"https://api.apilayer.net/weatherstack/current?access_key=YOUR_API_KEY&query={city}"

    response = requests.get(url)

    return response.json()


# -------------------------------------------
# MCP SERVER CONFIGURATION (NEW)
# -------------------------------------------

mcp_client = MultiServerMCPClient(
    {
        "fetch": {
            "transport": "stdio",
            "command": "uvx",
            "args": ["mcp-server-fetch"]
        },
        "calculator": {
            "transport": "stdio",
            "command": "uv",
            "args": [
            "run",
            "--with",
            "fastmcp",
            "fastmcp",
            "run",
            "C:\\NJ\\Projects\\LangGraph\\LangGraph-Chatbot\\mcp_server_calc.py"
            ]
        },
        "expense-tracker-remote": {
            "transport": "streamable_http",
            "url": "https://njnjpj.fastmcp.app/mcp",
            "headers": {"X-API-Key": "sk_nitin_secret_123"}
            #   "Authorization": f"Bearer {os.environ['HORIZON_API_KEY']}"
        }
    }
)

# Retrieve MCP tools
mcp_tools = asyncio.run(mcp_client.get_tools())


# -------------------------------------------
# Combine Existing + MCP Tools
# -------------------------------------------

tools = [
    search_tool,
    get_stock_price,
    get_weather_data,
    multiply_tool
]

# Add MCP tools
tools.extend(mcp_tools)

llm_with_tools = llm.bind_tools(tools)


# -------------------------------------------
# State
# -------------------------------------------

class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


# -------------------------------------------
# Define Functions
# -------------------------------------------

async def chat_node(state: ChatState):
    messages = state['messages']
    response = await llm_with_tools.ainvoke(messages)
    return {'messages': [response]}


tool_node = ToolNode(tools)


# -------------------------------------------
# Define Graph
# -------------------------------------------

graph = StateGraph(ChatState)

graph.add_node('chat_node', chat_node)
graph.add_node('tools', tool_node)

graph.add_edge(START, 'chat_node')

graph.add_conditional_edges(
    'chat_node',
    tools_condition
)

graph.add_edge('tools', 'chat_node')


# -------------------------------------------
# SQLite Checkpointer
# -------------------------------------------
async def stream_chat(input_data, config):
    async with AsyncSqliteSaver.from_conn_string('chatbot.db') as checkpointer:
        chatbot = graph.compile(checkpointer=checkpointer)

        async for chunk in chatbot.astream(
            input_data,
            config=config,
            stream_mode="messages"
        ):
            yield chunk

# -------------------------------------------
# Retrieve All Threads
# -------------------------------------------
DB_PATH = "chatbot.db"

def retrieve_all_threads():

    try:
        with sqlite3.connect(DB_PATH) as conn:

            result = conn.execute(
                "SELECT DISTINCT thread_id FROM checkpoints"
            ).fetchall()

            return [row[0] for row in result]

    except sqlite3.OperationalError:
        return []

async def load_conversation_async(thread_id):

    async with AsyncSqliteSaver.from_conn_string(DB_PATH) as checkpointer:

        chatbot = graph.compile(checkpointer=checkpointer)

        state = await chatbot.aget_state(
            config={
                'configurable': {
                    'thread_id': thread_id
                }
            }
        )

        return state.values.get('messages', [])
