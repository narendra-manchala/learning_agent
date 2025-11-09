# app.py

import streamlit as st
from langchain_core.messages import HumanMessage, AIMessage
from src.agent_core import get_agent_workflow # <-- Import the builder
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

# --- 2. NEW: LLM Selector in Sidebar ---
with st.sidebar:
    st.header("Settings")
    llm_choice = st.radio(
        "Choose your LLM:",
        ("Llama (Local)", "Gemini (Online)"),
        key="llm_choice_radio"
    )
    # Map friendly name to key
    llm_key = "local" if llm_choice == "Llama (Local)" else "gemini"

# --- 3. Initialize Agent and Session State ---

def initialize_database():
    conn = sqlite3.connect("memory.db", check_same_thread=False)
    atexit.register(conn.close)
    return conn

def get_compiled_app(llm_to_use: str):
    """Compiles the agent graph with the chosen LLM."""
    if "db_conn" not in st.session_state:
        st.session_state.db_conn = initialize_database()
    
    conn = st.session_state.db_conn
    checkpointer = SqliteSaver(conn=conn)
    
    # Get the uncompiled graph definition
    workflow = get_agent_workflow(llm_choice=llm_to_use)
    
    # Compile the graph
    return workflow.compile(checkpointer=checkpointer)

# --- 4. Re-compile agent if choice changes ---
# We store the *key* of the currently compiled LLM
if "current_llm" not in st.session_state:
    st.session_state.current_llm = None

# If the user's choice is different from the compiled agent, re-compile
if st.session_state.current_llm != llm_key:
    with st.spinner(f"Loading {llm_choice}..."):
        # Re-compile the agent with the new choice
        st.session_state.agent_app = get_compiled_app(llm_to_use=llm_key)
        # Store the key of the new agent
        st.session_state.current_llm = llm_key
        # Clear chat history when switching models (optional, but cleaner)
        st.session_state.messages = []
        st.session_state.thread_id = f"user-session-{llm_key}"

# Get the compiled app and thread config
app = st.session_state.agent_app
config = {"configurable": {"thread_id": st.session_state.thread_id}}

# --- 5. Display Chat History ---
# (Unchanged)
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# --- 6. Handle New User Input ---
# (Unchanged)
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
            
            # --- START OF FIX ---
            # Get the raw content from the last message
            raw_content = result["messages"][-1].content
            
            agent_response = "" # Initialize an empty string
            
            if isinstance(raw_content, str):
                # This is a simple string (like Llama's output)
                agent_response = raw_content
            
            elif isinstance(raw_content, list):
                # This is a list of parts (like Gemini's output)
                # We loop through it and extract all text parts.
                for part in raw_content:
                    if isinstance(part, dict) and part.get('type') == 'text':
                        agent_response += part.get('text', '')
            
            if not agent_response: # Fallback if something unexpected happens
                agent_response = str(raw_content)
            # --- END OF FIX ---
            
            response_placeholder.markdown(agent_response)
            st.session_state.messages.append({"role": "assistant", "content": agent_response})
        
        except Exception as e:
            if "GOOGLE_GEMINI_API_KEY" in str(e):
                error_message = "Error: GOOGLE_GEMINI_API_KEY is not set. Please add it to your .env file."
                response_placeholder.error(error_message)
            else:
                error_message = f"[ERROR] Agent failed. Details: {e}"
                response_placeholder.error(error_message)
            st.session_state.messages.append({"role": "assistant", "content": error_message})