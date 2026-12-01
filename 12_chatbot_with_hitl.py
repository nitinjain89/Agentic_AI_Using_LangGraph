from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.message import add_messages
from typing import TypedDict, Annotated
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, BaseMessage, AIMessage
from langchain_core.tools import tool
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import interrupt, Command
from dotenv import load_dotenv
import requests

load_dotenv()

llm = ChatGroq(model='qwen/qwen3.8-27b')

@tool
def get_stock_price(symbol: str) -> dict:
    """
    Fetch latest stock price for a given symbol (e.g. - 'AAPL', 'TSLA')
    using alpha vantage with api key in the url
    """

    url = f"https://www.alphavantage.co/query?function=GLOBAL_QUOTE&symbol={symbol}&apikey=25CZL2F15ZNJ7GXA"

    r = requests.get(url)

    return r.json()

@tool
def purchase_stock(symbol: str, quantity: int) -> dict:
    """
    This tool purchase given quantity of a stock symbol
    
    HUMAN-IN-THE-LOOP
    Before confirming the purchase, this tool will interrupt
    and wait for a human decision ("yes"/ "no")
    """
    decision = interrupt(f"Approve buying {quantity} shares of {symbol}? (yes/no)")

    if isinstance(decision, str) and decision.lower() == "yes":
        return {
            'status': 'success',
            'message': f"Purchase order placed for {quantity} shares of {symbol}",
            'symbol': symbol,
            'quantity': quantity
        }
    else:
        return {
            'status': 'cancelled',
            'message': f"Purchase of {quantity} shares of {symbol} was declined by human.",
            'symbol': symbol,
            'quantity': quantity
        }

tools = [get_stock_price, purchase_stock]
llm_with_tools = llm.bind_tools(tools)

class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

def chat_node(state: ChatState):
    messages = state['messages']
    response = llm_with_tools.invoke(messages)
    return {'messages': [response]}

tool_node = ToolNode(tools)

graph = StateGraph(ChatState)

graph.add_node('chat_node', chat_node)
graph.add_node('tools', tool_node)

graph.add_edge(START, 'chat_node')
graph.add_conditional_edges('chat_node', tools_condition)
graph.add_edge('tools', 'chat_node')

checkpointer = InMemorySaver()
chatbot = graph.compile(checkpointer=checkpointer)

if __name__ == '__main__':

    thread_id = 'demo-thread'
    config = {'configurable':{'thread_id':thread_id}}

    while True:
        user_input = input("You: ")
        if user_input.lower().strip() in ('exit', 'bye'):
            print("Goodbye!")
            break

        state = {'messages': [HumanMessage(content=user_input)]}

        result = chatbot.invoke(state, config=config)

        interrupts = result.get("__interrupt__", [])

        if interrupts:
            prompt_to_human = interrupts[0].value
            print(f"HITL: {prompt_to_human}")
            decision = input("Your decision: ").strip().lower()

            result = chatbot.invoke(
                Command(resume=decision),
                config=config
            )

        print("Bot: ", result['messages'][-1].content)

