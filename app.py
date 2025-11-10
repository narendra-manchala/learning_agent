# app.py

import streamlit as st
from langchain_core.messages import HumanMessage, AIMessage
from src.agent_core import get_agent_workflow # Import the builder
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

# --- 2. Helper Functions for Database ---

@st.cache_data(ttl=30) # Cache for 30s to avoid constant DB queries
def get_thread_ids(llm_key):
    """Fetch all unique thread IDs for the selected LLM prefix."""

    if "db_conn" not in st.session_state:
        # Fallback in case this runs first (shouldn't happen, but safe)
        st.session_state.db_conn = sqlite3.connect("memory.db", check_same_thread=False)
        atexit.register(st.session_state.db_conn.close)
    
    conn = st.session_state.db_conn # <-- Get the connection here

    prefix = f"{llm_key}-%"
    try:
        with conn:
            cursor = conn.cursor()
            query = "SELECT DISTINCT thread_id FROM checkpoints WHERE thread_id LIKE ?"
            cursor.execute(query, (prefix,))
            rows = cursor.fetchall()
            # Strip the prefix to show a clean name in the UI
            return [row[0].replace(f"{llm_key}-", "", 1) for row in rows]
    except Exception as e:
        st.error(f"Failed to load threads: {e}")
        return []

def load_chat_history(app, thread_id):
    """Load the chat history for a given thread_id."""
    try:
        config = {"configurable": {"thread_id": thread_id}}
        state = app.checkpointer.get(config)
        history = []
        if state:
            messages = state.get("messages", [])
            for msg in messages:
                if isinstance(msg, HumanMessage):
                    history.append({"role": "user", "content": msg.content})
                elif isinstance(msg, AIMessage):
                    # Handle both Llama (str) and Gemini (list)
                    content = msg.content
                    if isinstance(content, list):
                        content = "".join(part.get('text', '') for part in content if isinstance(part, dict) and part.get('type') == 'text')
                    history.append({"role": "assistant", "content": content})
        return history
    except Exception as e:
        st.error(f"Failed to load history: {e}")
        return []

# --- 3. Initialize Database Connection in Session State ---
if "db_conn" not in st.session_state:
    st.session_state.db_conn = sqlite3.connect("memory.db", check_same_thread=False)
    # Register a function to close the connection when the script exits
    atexit.register(st.session_state.db_conn.close)

conn = st.session_state.db_conn

# --- 4. Sidebar UI (Thread Management) ---
with st.sidebar:
    st.header("Settings")
    
    # LLM Selector
    llm_choice = st.radio(
        "Choose your LLM:",
        ("Llama (Local)", "Gemini (Online)"),
        key="llm_choice_radio"
    )
    llm_key = "local" if llm_choice == "Llama (Local)" else "gemini"

    st.divider()
    
    # Thread Creation
    new_thread_name = st.text_input("New Thread Name", key="new_thread_name_input")
    if st.button("Start New Thread"):
        if new_thread_name:
            # Set this as the selected thread, it will be created on first message
            st.session_state.selected_thread = new_thread_name
            st.rerun() # Rerun to update the selectbox
        else:
            st.warning("Please enter a name for the new thread.")
    
    st.divider()

    # Thread Selection
    available_threads = get_thread_ids(llm_key)
    
    # Check if a thread is already selected, if not, set a default
    if "selected_thread" not in st.session_state:
        st.session_state.selected_thread = "default" if "default" in available_threads else (available_threads[0] if available_threads else "default")

    # Use the 'index' to pre-select the current thread
    try:
        current_index = available_threads.index(st.session_state.selected_thread)
    except ValueError:
        # If the selected thread isn't in the list (e.g., new thread), add it
        if st.session_state.selected_thread not in available_threads:
            available_threads.insert(0, st.session_state.selected_thread)
        current_index = 0

    selected_thread = st.selectbox(
        "Existing Threads",
        options=available_threads,
        index=current_index,
        key="thread_selector"
    )
    st.session_state.selected_thread = selected_thread


# --- 5. Agent and History Loading Logic ---

def get_compiled_app(llm_to_use: str):
    """Compiles the agent graph with the chosen LLM."""
    checkpointer = SqliteSaver(conn=conn)
    workflow = get_agent_workflow(llm_choice=llm_to_use)
    return workflow.compile(checkpointer=checkpointer)

# Create the full thread_id (e.g., "gemini-My Python Test")
full_thread_id = f"{llm_key}-{st.session_state.selected_thread}"

# Check if the LLM or Thread has changed. If so, reload everything.
if "current_thread_id" not in st.session_state or st.session_state.current_thread_id != full_thread_id:
    
    with st.spinner(f"Loading {llm_choice} & Thread '{st.session_state.selected_thread}'..."):
        # Compile the agent
        st.session_state.agent_app = get_compiled_app(llm_to_use=llm_key)
        
        # Load the history for this thread
        st.session_state.messages = load_chat_history(st.session_state.agent_app, full_thread_id)
        
        # Store the new state
        st.session_state.current_thread_id = full_thread_id
        st.session_state.current_llm = llm_key

# Get the compiled app and thread config
app = st.session_state.agent_app
config = {"configurable": {"thread_id": st.session_state.current_thread_id}}

# --- 6. Display Chat History ---
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# --- 7. Handle New User Input ---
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
            
            # (Logic for parsing Llama/Gemini output is unchanged)
            raw_content = result["messages"][-1].content
            agent_response = ""
            if isinstance(raw_content, str):
                agent_response = raw_content
            elif isinstance(raw_content, list):
                for part in raw_content:
                    if isinstance(part, dict) and part.get('type') == 'text':
                        agent_response += part.get('text', '')
            if not agent_response: agent_response = str(raw_content)
            
            response_placeholder.markdown(agent_response)
            st.session_state.messages.append({"role": "assistant", "content": agent_response})
        
        except Exception as e:
            # (Error handling is unchanged)
            if "GOOGLE_GEMINI_API_KEY" in str(e):
                error_message = "Error: GOOGLE_GEMINI_API_KEY is not set. Please add it to your .env file."
                response_placeholder.error(error_message)
            else:
                error_message = f"[ERROR] Agent failed. Details: {e}"
                response_placeholder.error(error_message)
            st.session_state.messages.append({"role": "assistant", "content": error_message})