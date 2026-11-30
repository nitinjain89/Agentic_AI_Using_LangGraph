import streamlit as st
from langgraph_backend_rag import chatbot, retrieve_all_threads, load_pdf_for_rag
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
import uuid
import os
import tempfile

# **************************Utility Functions*************************

def generate_thread_id():
    thread_id = uuid.uuid4()
    return thread_id

def reset_chat():
    thread_id = generate_thread_id()
    st.session_state['thread_id'] = thread_id
    add_thread(thread_id)
    st.session_state['message_history'] = []

def add_thread(thread_id):
    if thread_id not in st.session_state['chat_threads']:
        st.session_state['chat_threads'].append(thread_id)

def load_conversation(thread_id):
    return chatbot.get_state(config={'configurable':{'thread_id':thread_id}}).values['messages']

# **************************Session Setup*****************************

if 'message_history' not in st.session_state:
    st.session_state['message_history'] = []

if 'thread_id' not in st.session_state:
    st.session_state['thread_id'] = generate_thread_id()

if 'chat_threads' not in st.session_state:
    st.session_state['chat_threads'] = retrieve_all_threads()

if 'uploaded_pdf_signature' not in st.session_state:
    st.session_state['uploaded_pdf_signature'] = None

add_thread(st.session_state['thread_id'])

# *************************Sidebar UI**********************************

st.sidebar.title('LangGraph Chatbot')

if st.sidebar.button('New Chat'):
    reset_chat()

# PDF Uploader: sirf nayi file aane par hi load_pdf_for_rag chalega
uploaded_pdf = st.sidebar.file_uploader("Upload PDF", type=["pdf"])
if uploaded_pdf is not None:
    file_signature = f"{uploaded_pdf.name}:{uploaded_pdf.size}"
    if st.session_state['uploaded_pdf_signature'] != file_signature:
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                tmp_file.write(uploaded_pdf.getvalue())
                tmp_path = tmp_file.name

            status_msg = load_pdf_for_rag(tmp_path)
            st.session_state['uploaded_pdf_signature'] = file_signature
            st.sidebar.success(status_msg)
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.remove(tmp_path)


st.sidebar.header('My Conversations')

for thread_id in st.session_state['chat_threads'][::-1]:
    if st.sidebar.button(str(thread_id)):
        st.session_state['thread_id'] = thread_id
        messages = load_conversation(thread_id)

        temp_messages = []

        for msg in messages:
            if isinstance(msg, HumanMessage):
                role = 'user'
            else:
                role = 'assistant'

            temp_messages.append({'role': role, 'content': msg.content})

        st.session_state['message_history'] = temp_messages

# *****************************Main UI*********************************

# load messages from message history 
for message in st.session_state['message_history']:
    with st.chat_message(message['role']):
        st.text(message['content'])

user_input = st.chat_input('Type here')

if user_input:

    # first add the message to the message history
    st.session_state['message_history'].append({'role':'user', 'content': user_input})
    with st.chat_message('user'):
        st.text(user_input)

    CONFIG = {'configurable': {'thread_id': st.session_state['thread_id']}}
    with st.chat_message('assistant'):
        status_holder = {"box": None}
        def ai_only_stream():
            for message_chunk, metadata in chatbot.stream(
                {'messages': [HumanMessage(content=user_input)]},
                config = CONFIG,
                stream_mode = 'messages'
            ):
                if isinstance(message_chunk, ToolMessage):
                    tool_name = getattr(message_chunk, "name", "tool")
                    if status_holder["box"] is None:
                        status_holder["box"] = st.status(
                            f" Using '{tool_name}' ...new", expanded=True
                        )
                    else:
                        status_holder["box"].update(
                            label=f"🛠️ Using '{tool_name}' ...update",
                            state= "running",
                            expanded=True
                        )

                if isinstance(message_chunk, AIMessage):
                    yield message_chunk.content

        ai_message = st.write_stream(ai_only_stream())

        # Finalize only if tool was actually used
        if status_holder["box"] is not None:
            status_holder["box"].update(
                label= "✅ Tool finished",
                state= "complete",
                expanded=False
            )
        
    # Now add the message to the message history
    st.session_state['message_history'].append({'role':'assistant', 'content': ai_message})