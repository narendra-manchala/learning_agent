# src/agent_core.py

from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI # <-- 1. IMPORT GEMINI
from langchain_google_community import GoogleSearchAPIWrapper
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.tools import tool
from langgraph.graph import StateGraph, END
from typing import TypedDict, Annotated, Sequence
import operator
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, ToolMessage
from langchain_core.prompts import PromptTemplate
import re

# Import configuration
from src.config import (
    LLM_MODEL_LOCAL, LLM_MODEL_GEMINI, GEMINI_API_KEY, SEARCH_API_KEY,
    EMBEDDING_MODEL, VECTOR_DB_PATH, 
    SYSTEM_PROMPT, SUMMARIZER_PROMPT, RAG_FILTER_PROMPT
)

# --- 1. Tool Definitions & RAG Setup ---
# (RAG setup: embeddings, vectorstore, retriever, text_splitter... all unchanged)
# ...
try:
    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
    # (Rest of RAG setup...)
    vectorstore = Chroma(persist_directory=VECTOR_DB_PATH, embedding_function=embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)

    # (retrieve_memories tool logic is unchanged)
    @tool
    def retrieve_memories(query: str) -> str:
        """Searches..."""
        # ... (logic unchanged)
        print(f"--- [RAG Tool] Retrieving memories for query: '{query}' ---")
        retrieved_docs = retriever.invoke(query)
        if not retrieved_docs:
             #...
            return "No relevant memories found."
        
        memories_text = "\n".join(
            [f"Memory {i+1}: {doc.page_content}" for i, doc in enumerate(retrieved_docs)]
        )
        filter_prompt = PromptTemplate.from_template(RAG_FILTER_PROMPT)
        # We need to define the 'llm' for this tool dynamically
        # We'll pass it in.
        
        # *** MODIFICATION ***
        # We can't use the module-level 'llm' here anymore.
        # Instead, we'll create a simple, local-only LLM for this tool
        # to keep it fast and consistent.
        filter_llm = ChatOllama(model=LLM_MODEL_LOCAL, temperature=0.0)
        filter_chain = filter_prompt | filter_llm
        
        print("--- [RAG Tool] Filtering retrieved memories for relevance... ---")
        try:
            response = filter_chain.invoke({"query": query, "memories": memories_text})
            # ... (rest of filtering logic unchanged)
            filtered_memories = response.content if hasattr(response, 'content') else str(response)
            if filtered_memories.strip().lower() == 'none':
                return "No relevant memories found."
            else:
                return filtered_memories
        except Exception as e:
            return memories_text # Fallback

    @tool
    def save_memory(text_to_save: str) -> str:
        """Saves a new memory..."""
        # (logic unchanged)
        # ...

except Exception as e:
    print(f"FATAL ERROR: Could not initialize RAG components: {e}")
    # ...

@tool
def web_search(query: str) -> str:
    """Searches Google for current information..."""
    # *** MODIFICATION ***
    # Explicitly pass the search API key
    search_wrapper = GoogleSearchAPIWrapper(google_api_key=SEARCH_API_KEY)
    return search_wrapper.run(query)

tools = [web_search, retrieve_memories, save_memory]


# --- 2. Agent State Definition ---
# (Unchanged)
class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], operator.add]

# --- 3. Graph Node Definitions ---
# We no longer define llm, llm_with_tools, or summarizer_llm here.
# They will be created *inside* get_agent_workflow.

# (run_agent, execute_tools, and save_memory_node now need to be defined
# *inside* get_agent_workflow or be passed the llm objects)

# Let's refactor to make them methods of a class.
# A simpler way is to define them inside get_agent_workflow.

# --- 4. Graph Edge Definition ---
# (should_continue is unchanged)
def should_continue(state: AgentState):
    # ... (logic unchanged)
    last_message = state['messages'][-1]
    if last_message.tool_calls:
        return "execute_tools"
    else:
        return "save_memory_node"

# --- 5. Graph Definition (MAJOR CHANGES) ---

def get_agent_workflow(llm_choice: str): 
    """Builds and returns the uncompiled agent graph based on LLM choice."""
    
    # 1. Create the LLM instances based on the choice
    if llm_choice == "gemini":
        print("--- Initializing Gemini LLM ---")
        llm = ChatGoogleGenerativeAI(
            model=LLM_MODEL_GEMINI, 
            google_api_key=GEMINI_API_KEY,
            temperature=0.5
        )
        # Use a faster, cheaper model for summarization
        summarizer_llm = ChatGoogleGenerativeAI(
            model=LLM_MODEL_GEMINI, 
            google_api_key=GEMINI_API_KEY,
            temperature=0.0
        )
    else: # Default to local
        print("--- Initializing Local Llama LLM ---")
        llm = ChatOllama(model=LLM_MODEL_LOCAL, temperature=0.5)
        summarizer_llm = ChatOllama(model=LLM_MODEL_LOCAL, temperature=0.0)

    # Bind tools to the chosen main LLM
    llm_with_tools = llm.bind_tools(tools)

    # 2. Define Graph Nodes (now *inside* this function)
    # These functions now have access to the 'llm' objects defined above.
    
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
        # (Rest of logic unchanged)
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

    def save_memory_node(state: AgentState):
        """Silently reviews the last 2 messages and saves any new facts."""
        print("--- [Memory Node] Checking for new facts... ---")
        last_two_messages = state['messages'][-2:]
        conversation_snippet = "\n".join(
            [f"{msg.type}: {msg.content}" for msg in last_two_messages]
        )
        prompt = f"{SUMMARIZER_PROMPT}\n\nConversation Snippet:\n{conversation_snippet}\n\nFact:"
        
        try:
            # Use the summarizer_llm defined above
            response = summarizer_llm.invoke(prompt)
            summary = response.content if hasattr(response, 'content') else str(response)
            summary = summary.strip()
            
            if summary.lower() != "none" and summary:
                print(f"--- [Memory Node] Saving: '{summary}' ---")
                docs = text_splitter.create_documents([summary])
                vectorstore.add_documents(docs)
            else:
                print("--- [Memory Node] No new facts to save. ---")
        except Exception as e:
            print(f"--- [Memory Node] Error during summarization: {e} ---")
        return {}

    # 3. Build the graph (Unchanged)
    workflow = StateGraph(AgentState)
    workflow.add_node("run_agent", run_agent)
    workflow.add_node("execute_tools", execute_tools)
    workflow.add_node("save_memory_node", save_memory_node)
    workflow.set_entry_point("run_agent")
    workflow.add_conditional_edges(
        "run_agent",
        should_continue,
        {"execute_tools": "execute_tools", "save_memory_node": "save_memory_node"}
    )
    workflow.add_edge("execute_tools", "run_agent")
    workflow.add_edge("save_memory_node", END)

    print("--- Agent Workflow Defined ---")
    return workflow