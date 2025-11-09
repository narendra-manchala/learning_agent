# src/agent_core.py
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_google_community import GoogleSearchAPIWrapper
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.tools import tool
from langgraph.graph import StateGraph, END
# from langgraph.checkpoint.sqlite import SqliteSaver
from typing import TypedDict, Annotated, Sequence
import operator
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, ToolMessage

# Import configuration from our config file
from src.config import LLM_MODEL, EMBEDDING_MODEL, VECTOR_DB_PATH, SYSTEM_PROMPT

# --- 1. Tool Definitions ---

@tool
def web_search(query: str) -> str:
    """Searches Google for current information to answer questions about recent events or complex facts."""
    search_wrapper = GoogleSearchAPIWrapper()
    return search_wrapper.run(query)

# We define the RAG tools here, as they are part of the agent's core capabilities
try:
    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
    vectorstore = Chroma(persist_directory=VECTOR_DB_PATH, embedding_function=embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    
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

    tools = [web_search, retrieve_memories, save_memory]

except Exception as e:
    print(f"FATAL ERROR: Could not initialize RAG tools. Is Ollama running and '{EMBEDDING_MODEL}' pulled?")
    print(f"Details: {e}")
    tools = [web_search] # Fallback to only web search

# --- 2. Agent State Definition ---

class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], operator.add]

# --- 3. Graph Node Definitions ---

llm = ChatOllama(model=LLM_MODEL, temperature=0.5)
llm_with_tools = llm.bind_tools(tools)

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

# --- 4. Graph Edge Definition ---

def should_continue(state: AgentState):
    last_message = state['messages'][-1]
    if last_message.tool_calls:
        return "execute_tools"
    else:
        return END

# --- 5. Graph Compilation ---

def get_agent_workflow(): # <-- RENAMED
    """Builds and returns the uncompiled agent graph."""
    workflow = StateGraph(AgentState)
    workflow.add_node("run_agent", run_agent)
    workflow.add_node("execute_tools", execute_tools)
    workflow.set_entry_point("run_agent")
    workflow.add_conditional_edges("run_agent", should_continue, {"execute_tools": "execute_tools", END: END})
    workflow.add_edge("execute_tools", "run_agent")

    # We do NOT compile it here anymore
    # We just return the workflow definition
    print("--- Agent Workflow Defined ---")
    return workflow

# def get_compiled_agent():
#     """Builds and compiles the agent graph, returning the runnable app."""
#     workflow = StateGraph(AgentState)
#     workflow.add_node("run_agent", run_agent)
#     workflow.add_node("execute_tools", execute_tools)
#     workflow.set_entry_point("run_agent")
#     workflow.add_conditional_edges("run_agent", should_continue, {"execute_tools": "execute_tools", END: END})
#     workflow.add_edge("execute_tools", "run_agent")

#     checkpointer = SqliteSaver.from_conn_string("memory.db")
#     app = workflow.compile(checkpointer=checkpointer)
    
#     print("--- Conceptual Coach (with RAG Memory) Initialized ---")
#     print(f"LLM: {LLM_MODEL} | Embeddings: {EMBEDDING_MODEL}")
#     print(f"Tools loaded: {[t.name for t in tools]}")
#     return app