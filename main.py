# main.py
from langchain_core.messages import HumanMessage
from src.agent_core import get_compiled_agent

# Get the compiled agent graph
app = get_compiled_agent()

def chat_with_agent():
    THREAD_ID = "user-1-learning-session"
    print("\n---")
    print("What concept would you like to learn today? (Type 'quit' or 'exit' to end)")
    
    while True:
        try:
            user_input = input("\nYou: ")
            if user_input.lower() in ["quit", "exit"]:
                print("Conceptual Coach: Happy learning! Goodbye.")
                break
            
            # Define the input for the graph
            inputs = {"messages": [HumanMessage(content=user_input)]}
            # Define the configuration for the graph (to track the conversation thread)
            config = {"configurable": {"thread_id": THREAD_ID}}
            
            # Invoke the graph
            result = app.invoke(inputs, config=config)
            
            # The final AI response is the last message in the state
            agent_response = result["messages"][-1].content
            print(f"\nConceptual Coach: {agent_response}")

        except Exception as e:
            print(f"\n[ERROR] Agent failed to complete a step. Details: {e}")
            print("Please try rephrasing your question or check your Ollama connection.")
            
if __name__ == "__main__":
    chat_with_agent()