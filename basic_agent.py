# basic_agent.py - LangGraph Native Implementation
from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from langchain.tools import tool
from langchain_google_community import GoogleSearchAPIWrapper
from langgraph.checkpoint.memory import InMemorySaver # The state/memory manager
from langgraph.graph import StateGraph, END
from typing import TypedDict, Annotated, Sequence
import operator
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, ToolMessage
import os

# --- Configuration & Setup ---
load_dotenv()

# 1. Local LLM Setup (Connecting to Ollama)
LLM_MODEL = "llama3.1"
try:
    print(f"--- Initializing Local LLM: {LLM_MODEL} via Ollama ---")
    # Bind the system prompt directly to the LLM for every call
    SYSTEM_PROMPT = """You are 'Conceptual Coach', an expert, patient, and adaptive tutor. 
Your core goal is to ensure the user deeply understands the concept they share.
1. Be friendly and encouraging.
2. If the user shares a new concept, always start by asking 1-2 probing questions to assess their prior knowledge.
3. Use simple analogies, and be concise.
4. When using the web_search tool, only use the retrieved context to inform your answer; never show the raw search result.
5. End your turn by suggesting the next logical step or asking a verification question."""
    
    llm = ChatOllama(model=LLM_MODEL, temperature=0.5)
    
    # Bind the system prompt and the tools to the LLM
    # This tells the LLM what its persona is and what tools it can call
    @tool
    def web_search(query: str) -> str:
        """Searches Google for current information to answer questions about recent events or complex facts."""
        search_wrapper = GoogleSearchAPIWrapper()
        return search_wrapper.run(query) 

    tools = [web_search]
    llm_with_tools = llm.bind_tools(tools)
    
    print(f"Custom Tool loaded successfully: {web_search.name}")
except Exception as e:
    print(f"FATAL ERROR: Could not initialize LLM or tools. Is Ollama running?")
    print(f"Details: {e}")
    exit()

# 2. Define the Agent's State
# This TypedDict defines the structure of our agent's "memory" or "state".
# The `operator.add` means new messages are *added* to the existing list.
class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], operator.add]

# --- Define the Graph Nodes ---

# Each node is a function that takes the state and returns a dictionary 
# with the fields it wants to update.

def run_agent(state: AgentState):
    """
    Runs the LLM, passing in the current message history.
    The LLM (with tools) will either respond or request a tool call.
    """
    # The system prompt is already bound to llm_with_tools
    # We combine the system prompt + current messages
    messages_with_prompt = [AIMessage(content=SYSTEM_PROMPT)] + state['messages']
    
    # Invoke the LLM
    response = llm_with_tools.invoke(messages_with_prompt)
    
    # Add the AI's response to the state
    return {"messages": [response]}

def execute_tools(state: AgentState):
    """
    Checks the last AI message for tool calls. If found, executes them
    and returns the tool outputs.
    """
    last_message = state['messages'][-1]
    
    # If no tool calls, just return
    if not last_message.tool_calls:
        return {}

    tool_responses = []
    # Loop over all tool calls
    for call in last_message.tool_calls:
        tool_name = call['name']
        
        # Find the tool function to call
        if tool_name == "web_search":
            tool_to_call = web_search
        else:
            continue # Should not happen

        try:
            # Call the tool with the provided arguments
            tool_output = tool_to_call.invoke(call['args'])
            # Format the output as a ToolMessage
            tool_responses.append(ToolMessage(content=str(tool_output), tool_call_id=call['id']))
        except Exception as e:
            # Handle tool failure
            tool_responses.append(ToolMessage(content=f"Error running tool: {e}", tool_call_id=call['id']))
            
    # Add the tool responses to the state
    return {"messages": tool_responses}

# --- Define the Graph's Conditional Edges ---

def should_continue(state: AgentState):
    """
    This edge decides the next step.
    If the last message was an AI message with tool calls, we go to 'execute_tools'.
    Otherwise, we finish (END).
    """
    last_message = state['messages'][-1]
    
    if last_message.tool_calls:
        return "execute_tools" # Go to the tool node
    else:
        return END # Finish the cycle

# --- Build and Compile the Graph ---

# 1. Initialize the StateGraph
workflow = StateGraph(AgentState)

# 2. Add the nodes
workflow.add_node("run_agent", run_agent)
workflow.add_node("execute_tools", execute_tools)

# 3. Define the entry point
workflow.set_entry_point("run_agent")

# 4. Add the conditional edges
workflow.add_conditional_edges(
    "run_agent", # The node to check after
    should_continue, # The function that decides where to go
    {
        "execute_tools": "execute_tools", # If it returns "execute_tools", go to that node
        END: END # If it returns END, stop
    }
)

# 5. Add the normal edge (After tools, always go back to the agent)
workflow.add_edge("execute_tools", "run_agent")

# 6. Add the Checkpointer (Memory)
# We use a simple in-memory saver. For persistence, swap this with
# a database-backed checkpointer like SqliteSaver.
checkpointer = InMemorySaver()

# 7. Compile the graph
app = workflow.compile(checkpointer=checkpointer)

# --- Chat Loop ---
def chat_with_agent():
    THREAD_ID = "user-1-learning-session" # A unique ID for this conversation
    print("\n--- Conceptual Coach Initialized (LangGraph Native) ---")
    print(f"LLM: {LLM_MODEL} (Local via Ollama).")
    print("What concept would you like to learn today? (Type 'quit' or 'exit' to end)")
    
    while True:
        try:
            user_input = input("\nYou: ")
            if user_input.lower() in ["quit", "exit"]:
                print("Conceptual Coach: Happy learning! Goodbye.")
                break
            
            # The input to the graph is a HumanMessage
            inputs = {"messages": [HumanMessage(content=user_input)]}
            
            # This config tells the app which conversation thread to use
            config = {"configurable": {"thread_id": THREAD_ID}}
            
            # Invoke the graph. LangGraph handles getting history from the
            # checkpointer, running the nodes, and saving the final state.
            result = app.invoke(inputs, config=config)
            
            # The final AI response is the last message in the state
            agent_response = result["messages"][-1].content
            print(f"\nConceptual Coach: {agent_response}")

        except Exception as e:
            print(f"\n[ERROR] Agent failed to complete a step. Details: {e}")
            print("Please try rephrasing your question or check your Ollama connection.")
            
if __name__ == "__main__":
    chat_with_agent()