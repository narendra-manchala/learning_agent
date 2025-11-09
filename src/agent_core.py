# src/agent_core.py

# (All existing imports...)
from langchain_ollama import ChatOllama, OllamaEmbeddings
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

# Import configuration from our config file
# ### UPDATED IMPORT ###
from src.config import (
    LLM_MODEL, EMBEDDING_MODEL, VECTOR_DB_PATH, 
    SYSTEM_PROMPT, SUMMARIZER_PROMPT, RAG_FILTER_PROMPT
)

# --- 1. Tool Definitions & RAG Setup ---
# (This section is unchanged. All tools and RAG setup remain the same)
# ...
try:
    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
    vectorstore = Chroma(persist_directory=VECTOR_DB_PATH, embedding_function=embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    
    @tool
    def retrieve_memories(query: str) -> str:
        """
        Searches your long-term memory, filters for relevance, and
        returns only the memories that are relevant to the current query.
        """
        print(f"--- [RAG Tool] Retrieving memories for query: '{query}' ---")
        
        # 1. Retrieve docs from the vector store
        retrieved_docs = retriever.invoke(query)
        if not retrieved_docs:
            print("--- [RAG Tool] No memories found in vector store. ---")
            return "No relevant memories found."
        
        # Format the retrieved docs for the filter prompt
        memories_text = "\n".join(
            [f"Memory {i+1}: {doc.page_content}" for i, doc in enumerate(retrieved_docs)]
        )
        
        # 2. Create the filter prompt
        filter_prompt = PromptTemplate.from_template(RAG_FILTER_PROMPT)
        filter_chain = filter_prompt | llm 
        
        print("--- [RAG Tool] Filtering retrieved memories for relevance... ---")
        
        try:
            # 3. Call the LLM to filter the memories
            response = filter_chain.invoke({"query": query, "memories": memories_text})
            filtered_memories = response.content if hasattr(response, 'content') else str(response)
            
            # 4. Process the response
            if filtered_memories.strip().lower() == 'none':
                print("--- [RAG Tool] All retrieved memories were filtered out. ---")
                return "No relevant memories found."
            else:
                # The LLM returns the *text* of the relevant memories, so we just return that.
                print(f"--- [RAG Tool] Returning relevant memories: ---\n{filtered_memories}\n--------------------")
                return filtered_memories

        except Exception as e:
            print(f"--- [RAG Tool] Error during filtering: {e} ---")
            # Fallback: return unfiltered memories if filtering fails
            return memories_text

    @tool
    def save_memory(text_to_save: str) -> str:
        """Saves a new memory (like a learned concept or user preference) to your long-term storage."""
        # (logic unchanged)
        try:
            docs = text_splitter.create_documents([text_to_save])
            vectorstore.add_documents(docs)
            return "Memory saved successfully."
        except Exception as e:
            return f"Error saving memory: {e}"

except Exception as e:
    print(f"FATAL ERROR: Could not initialize RAG components: {e}")
    # Handle error...

@tool
def web_search(query: str) -> str:
    """Searches Google for current information..."""
    # (logic unchanged)
    search_wrapper = GoogleSearchAPIWrapper()
    return search_wrapper.run(query)

tools = [web_search, retrieve_memories, save_memory]


# --- 2. Agent State Definition ---
# (This section is unchanged)
class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], operator.add]


# --- 3. Graph Node Definitions ---

llm = ChatOllama(model=LLM_MODEL, temperature=0.5)
llm_with_tools = llm.bind_tools(tools)
# We create a separate LLM instance for the summarizer
summarizer_llm = ChatOllama(model=LLM_MODEL, temperature=0.0)

def run_agent(state: AgentState):
    """Runs the LLM, passing in the current message history."""
    # (logic unchanged)
    messages_with_prompt = [AIMessage(content=SYSTEM_PROMPT)] + state['messages']
    response = llm_with_tools.invoke(messages_with_prompt)
    return {"messages": [response]}

def execute_tools(state: AgentState):
    """Executes any tools called by the last AI message."""
    # (logic unchanged)
    # ...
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


### NEW MEMORY NODE ###
def save_memory_node(state: AgentState):
    """
    Silently reviews the last 2 messages and saves any new facts to RAG memory.
    """
    print("--- [Memory Node] Checking for new facts... ---")
    
    # Get the last two messages (User input + AI response)
    last_two_messages = state['messages'][-2:]
    
    # Format them for the summarizer
    conversation_snippet = "\n".join(
        [f"{msg.type}: {msg.content}" for msg in last_two_messages]
    )
    
    # Create the prompt for the summarizer LLM
    prompt = f"{SUMMARIZER_PROMPT}\n\nConversation Snippet:\n{conversation_snippet}\n\nFact:"
    
    try:
        # Call the summarizer LLM
        response = summarizer_llm.invoke(prompt)
        summary = response.content if hasattr(response, 'content') else str(response)
        
        summary = summary.strip()
        
        if summary.lower() != "none" and summary:
            # If we got a fact, save it to the vector store
            print(f"--- [Memory Node] Saving: '{summary}' ---")
            docs = text_splitter.create_documents([summary])
            vectorstore.add_documents(docs)
        else:
            print("--- [Memory Node] No new facts to save. ---")
            
    except Exception as e:
        print(f"--- [Memory Node] Error during summarization: {e} ---")
    
    # This node doesn't add to the message history, it just returns
    # an empty dict to signal it's done.
    return {}


# --- 4. Graph Edge Definition ---

### UPDATED EDGE LOGIC ###
def should_continue(state: AgentState):
    """
    This edge decides the next step.
    If the last message was an AI message with tool calls, we execute tools.
    Otherwise, we go to the new save_memory_node.
    """
    last_message = state['messages'][-1]
    
    if last_message.tool_calls:
        return "execute_tools"
    else:
        # Instead of END, go to the memory node
        return "save_memory_node"

# --- 5. Graph Definition ---

### UPDATED GRAPH WIRING ###
def get_agent_workflow(): 
    """Builds and returns the uncompiled agent graph."""
    workflow = StateGraph(AgentState)
    
    # Add all our nodes
    workflow.add_node("run_agent", run_agent)
    workflow.add_node("execute_tools", execute_tools)
    workflow.add_node("save_memory_node", save_memory_node) # Add the new node

    # Set the entry point
    workflow.set_entry_point("run_agent")

    # Add the conditional edges
    workflow.add_conditional_edges(
        "run_agent",
        should_continue,
        {
            "execute_tools": "execute_tools",
            "save_memory_node": "save_memory_node" # Point to the new node
        }
    )
    
    # Add the normal edges
    workflow.add_edge("execute_tools", "run_agent")
    workflow.add_edge("save_memory_node", END) # The memory node is now the final step

    print("--- Agent Workflow Defined ---")
    return workflow