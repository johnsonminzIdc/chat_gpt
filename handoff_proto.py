import openai
import threading
import queue
import os

# Set your API key here (or export as env variable)
openai.api_key = os.getenv("OPENAI_API_KEY") 
client = openai

# Global variables
llm_queue = queue.Queue()
current_prompt = "Hello! Ask me something."

# Thread: Handles LLM interaction
def handle_llm():
    global current_prompt
    while True:
        query = llm_queue.get()
        if query is None:
            break

        print(f"\n🟡 Sending query to LLM: {query}")

        try:
            llm_resp = client.chat.completions.create(
                model="gpt-3.5-turbo",  # or gpt-4
                messages=[
                    {"role": "user", "content": query}
                ],
                max_tokens=150,
                temperature=0.7
            )
            result = llm_resp.choices[0].message.content.strip()
        except Exception as e:
            result = f"[ERROR] {e}"

        print(f"🟢 LLM response: {result}")
        current_prompt = result

# Thread: Takes user input and sends to LLM
def handle_input():
    print("💬 Type your prompt below (or type 'exit' to quit):\n")
    while True:
        query = input("You: ")
        if query.lower().strip() == "exit":
            llm_queue.put(None)
            break
        llm_queue.put(query)

if __name__ == "__main__":
    # Start threads
    llm_thread = threading.Thread(target=handle_llm)
    llm_thread.start()

    handle_input()
    llm_thread.join()

    print("🛑 Program ended.")
