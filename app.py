# app.py

import streamlit as st
from langchain_core.messages import HumanMessage, AIMessage
# We will import the *uncompiled* graph builder
from src.agent_core import get_agent_workflow 
# We will also import the saver and sqlite3 here
from langgraph.checkpoint.sqlite import SqliteSaver
import sqlite3
import atexit

# --- 1. Page Configuration ---
st.set_page_config(
    page_title="Conceptual Coach",
    page_icon="🤖",
    layout="wide"
)
st.title("🤖 Conceptual Coach")

# --- 2. Initialize Agent and Session State ---

# This function will be called *only once* to set up the DB connection
def initialize_database():
    # Create a connection and store it in the session state
    conn = sqlite3.connect("memory.db", check_same_thread=False)
    # Register a function to close the connection when the script exits
    atexit.register(conn.close)
    return conn

# This function compiles the agent
def get_compiled_app():
    # Get the connection from session state (or create it)
    if "db_conn" not in st.session_state:
        st.session_state.db_conn = initialize_database()
    
    conn = st.session_state.db_conn
    
    # Get the checkpointer
    checkpointer = SqliteSaver(conn=conn)
    
    # Get the uncompiled graph
    workflow = get_agent_workflow()
    
    # Compile the graph with the checkpointer
    return workflow.compile(checkpointer=checkpointer)


# Initialize the agent app using the new function
if "agent_app" not in st.session_state:
    st.session_state.agent_app = get_compiled_app()

if "thread_id" not in st.session_state:
    st.session_state.thread_id = "user-streamlit-session"

if "messages" not in st.session_state:
    st.session_state.messages = []

# Get the compiled app and thread config
app = st.session_state.agent_app
config = {"configurable": {"thread_id": st.session_state.thread_id}}

# --- 3. Display Chat History ---
# (This part is unchanged)
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# --- 4. Handle New User Input ---
# (This part is unchanged)
if prompt := st.chat_input("What concept would you like to learn today?"):
    
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        response_placeholder = st.empty()
        response_placeholder.markdown("Thinking...")
        
        try:
            inputs = {"messages": [HumanMessage(content=prompt)]}
            result = app.invoke(inputs, config=config)
            agent_response = result["messages"][-1].content
            
            response_placeholder.markdown(agent_response)
            st.session_state.messages.append({"role": "assistant", "content": agent_response})
        
        except Exception as e:
            error_message = f"[ERROR] Agent failed to complete a step. Details: {e}"
            response_placeholder.error(error_message)
            st.session_state.messages.append({"role": "assistant", "content": error_message})