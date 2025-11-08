# basic_agent.py - LangGraph Native + RAG (All Corrected Imports)
from dotenv import load_dotenv
from langchain_ollama import ChatOllama, OllamaEmbeddings # Correct Ollama imports
from langchain.tools import tool
from langchain_google_community import GoogleSearchAPIWrapper
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import StateGraph, END
from typing import TypedDict, Annotated, Sequence
import operator
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, ToolMessage
import os

# --- NEW RAG IMPORTS (Corrected) ---
from langchain_chroma import Chroma # <-- THIS IS THE CORRECTED IMPORT
from langchain_text_splitters import RecursiveCharacterTextSplitter # Correct text splitter import

# --- Configuration & Setup ---
load_dotenv()

# 1. Local LLM Setup (Connecting to Ollama)
LLM_MODEL = "llama3.1"
try:
    print(f"--- Initializing Local LLM: {LLM_MODEL} via Ollama ---")
    llm = ChatOllama(model=LLM_MODEL, temperature=0.5)

    # --- NEW RAG SETUP (Embeddings and Vector Store) ---
    print("--- Initializing RAG Memory System (ChromaDB + Nomic) ---")
    
    # Initialize the local embedding model using the correct import
    embeddings = OllamaEmbeddings(model="nomic-embed-text") 
    
    # Initialize the Chroma vector store using the correct import
    vectorstore = Chroma(
        persist_directory="./chroma_db", 
        embedding_function=embeddings
    )
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    # --- END RAG SETUP ---

    # --- UPDATED SYSTEM PROMPT ---
    SYSTEM_PROMPT = """You are 'Conceptual Coach', an expert, patient, and adaptive tutor. 
Your core goal is to ensure the user deeply understands the concept they share.

**YOUR MEMORY:**
You have two new tools: `retrieve_memories` and `save_memory`.
1.  **ALWAYS** use `retrieve_memories` **before** answering a complex conceptual question. This helps you recall past lessons, user preferences, and learned analogies.
2.  If the user confirms they understand a concept, use `save_memory` to store a summary (e.g., "User understands 'recursion' using the 'Russian dolls' analogy.").
3.  Use `web_search` for new, real-time, or factual information you don't have.

**YOUR PROCESS:**
1.  Be friendly and encouraging.
2.  Start by asking probing questions.
3.  Use simple analogies, especially ones retrieved from your memory.
4.  End your turn by suggesting the next logical step.
"""
    
    # --- DEFINE ALL TOOLS ---
    @tool
    def web_search(query: str) -> str:
        """Searches Google for current information to answer questions about recent events or complex facts."""
        search_wrapper = GoogleSearchAPIWrapper()
        return search_wrapper.run(query) 

    @tool
    def retrieve_memories(query: str) -> str:
        """Searches your long-term memory for past conversations, user preferences, and learned concepts."""
        docs = retriever.invoke(query)
        if not docs:
            return "No relevant memories found."
        return "\n".join([doc.page_content for doc in docs])

    @tool
    def save_memory(text_to_save: str) -> str:
        """Saves a new memory (like a learned concept or user preference) to your long-term storage."""
        try:
            docs = text_splitter.create_documents([text_to_save])
            vectorstore.add_documents(docs)
            return "Memory saved successfully."
        except Exception as e:
            return f"Error saving memory: {e}"
    
    # --- BIND TOOLS TO LLM ---
    tools = [web_search, retrieve_memories, save_memory]
    llm_with_tools = llm.bind_tools(tools)
    
    print(f"Tools loaded: {[t.name for t in tools]}")
except Exception as e:
    print(f"FATAL ERROR: Could not initialize. Is Ollama running? Do you have 'nomic-embed-text'?")
    print(f"Details: {e}")
    exit()

# 2. Define the Agent's State (Unchanged)
class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], operator.add]

# 3. Define the Graph Nodes (Unchanged)
def run_agent(state: AgentState):
    """Runs the LLM, passing in the current message history."""
    messages_with_prompt = [AIMessage(content=SYSTEM_PROMPT)] + state['messages']
    response = llm_with_tools.invoke(messages_with_prompt)
    return {"messages": [response]}

def execute_tools(state: AgentState):
    """Executes any tools called by the last AI message."""
    last_message = state['messages'][-1]
    if not last_message.tool_calls:
        return {}

    tool_responses = []
    for call in last_message.tool_calls:
        tool_name = call['name']
        tool_to_call = next((t for t in tools if t.name == tool_name), None)
        if not tool_to_call:
            tool_responses.append(ToolMessage(content=f"Error: Tool '{tool_name}' not found.", tool_call_id=call['id']))
            continue

        try:
            tool_output = tool_to_call.invoke(call['args'])
            tool_responses.append(ToolMessage(content=str(tool_output), tool_call_id=call['id']))
        except Exception as e:
            tool_responses.append(ToolMessage(content=f"Error running tool {tool_name}: {e}", tool_call_id=call['id']))
            
    return {"messages": tool_responses}

# 4. Define the Graph's Conditional Edges (Unchanged)
def should_continue(state: AgentState):
    last_message = state['messages'][-1]
    if last_message.tool_calls:
        return "execute_tools"
    else:
        return END

# --- Build and Compile the Graph (Unchanged) ---
workflow = StateGraph(AgentState)
workflow.add_node("run_agent", run_agent)
workflow.add_node("execute_tools", execute_tools)
workflow.set_entry_point("run_agent")
workflow.add_conditional_edges("run_agent", should_continue, {"execute_tools": "execute_tools", END: END})
workflow.add_edge("execute_tools", "run_agent")

checkpointer = InMemorySaver()
app = workflow.compile(checkpointer=checkpointer)

# --- Chat Loop (Unchanged) ---
def chat_with_agent():
    THREAD_ID = "user-1-learning-session"
    print("\n--- Conceptual Coach (with RAG Memory) Initialized ---")
    print(f"LLM: {LLM_MODEL} (Local via Ollama).")
    print("What concept would you like to learn today? (Type 'quit' or 'exit' to end)")
    
    while True:
        try:
            user_input = input("\nYou: ")
            if user_input.lower() in ["quit", "exit"]:
                print("Conceptual Coach: Happy learning! Goodbye.")
                break
            
            inputs = {"messages": [HumanMessage(content=user_input)]}
            config = {"configurable": {"thread_id": THREAD_ID}}
            
            result = app.invoke(inputs, config=config)
            
            agent_response = result["messages"][-1].content
            print(f"\nConceptual Coach: {agent_response}")

        except Exception as e:
            print(f"\n[ERROR] Agent failed to complete a step. Details: {e}")
            print("Please try rephrasing your question or check your Ollama connection.")
            
if __name__ == "__main__":
    chat_with_agent()