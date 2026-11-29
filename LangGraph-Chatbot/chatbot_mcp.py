from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.message import add_messages
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, BaseMessage
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_mcp_adapters.client import MultiServerMCPClient
from typing import TypedDict, Annotated
import asyncio

from dotenv import load_dotenv

load_dotenv()

llm = ChatGroq(model='qwen/qwen3.8-27b')

client = MultiServerMCPClient(
    {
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
    }
}
)

class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

async def build_graph():
    tools = await client.get_tools()
    llm_with_tools = llm.bind_tools(tools)

    async def chat_node(state: ChatState):
        messages = state['messages']
        response = await llm_with_tools.ainvoke(messages)
        return {'messages': [response]}

    tool_node = ToolNode(tools)

    # defining graph and nodes
    graph = StateGraph(ChatState)

    graph.add_node("chat_node", chat_node)
    graph.add_node("tools", tool_node)

    graph.add_edge(START, "chat_node")
    graph.add_conditional_edges("chat_node", tools_condition)
    graph.add_edge("tools", "chat_node")

    chatbot = graph.compile()

    return chatbot

async def main():

    chatbot = await build_graph()

    result = await chatbot.ainvoke({'messages': [HumanMessage(content="product of 5 & 88 and answer like a joke")]})

    print(result['messages'][-1].content)

if __name__=="__main__":
    asyncio.run(main())