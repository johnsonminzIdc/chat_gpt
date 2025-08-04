import os
import re
import threading
import queue
from openai import OpenAI

# ——— Configuration ———
api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise RuntimeError("Please set the OPENAI_API_KEY environment variable")

client = OpenAI(api_key=api_key)

MODEL_NAME = "gpt-3.5-turbo"
MAX_TOKENS = 200
TEMPERATURE = 0.7

# ——— Globals ———
llm_queue = queue.Queue()
handoff_log = []

# ——— Contextualization & Handoff Logging ———
def process_query_contextually(query: str) -> str:
    q_lower = query.lower()
    enriched = query.strip()

    # watch → phone
    if "watch" in q_lower and "phone" in q_lower:
        enriched = re.sub(r"(?i)\b(on my )?(watch|phone)\b", "", query)
        handoff_log.append("⏭️ Handoff: Smartwatch ➜ Phone")
        return (
            "Earlier the user was on their watch and saw this. "
            "Now the user is on their phone and wants a detailed explanation:\n"
            f"{enriched.strip()}"
        )

    # unknown → watch
    if "watch" in q_lower:
        enriched = re.sub(r"(?i)\b(on my )?watch\b", "", query)
        handoff_log.append("⏭️ Handoff: Unknown ➜ Watch")
        return (
            "The user saw this on their smartwatch and wants a quick note:\n"
            f"{enriched.strip()}"
        )

    # unknown → phone
    if "phone" in q_lower:
        enriched = re.sub(r"(?i)\b(on my )?phone\b", "", query)
        handoff_log.append("⏭️ Handoff: Unknown ➜ Phone")
        return (
            "The user is now on their phone and wants an expanded view:\n"
            f"{enriched.strip()}"
        )

    # no device context
    return enriched

# ——— LLM Worker Thread ———
def handle_llm():
    while True:
        prompt = llm_queue.get()
        if prompt is None:
            break

        print(f"\n🟡 Original query: {prompt}")
        enriched = process_query_contextually(prompt)
        print(f"🔧 Enriched prompt: {enriched}")

        try:
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[{"role": "user", "content": enriched}],
                max_tokens=MAX_TOKENS,
                temperature=TEMPERATURE
            )
            answer = response.choices[0].message.content.strip()
        except Exception as e:
            answer = f"[ERROR] {e}"

        print(f"🟢 LLM response:\n{answer}")

# ——— User Input Thread ———
def handle_input():
    print("💬 Type your prompt (or 'exit' to quit):\n")
    while True:
        user_q = input("You: ").strip()
        if user_q.lower() == "exit":
            llm_queue.put(None)
            break
        llm_queue.put(user_q)

# ——— Main Entrypoint ———
if __name__ == "__main__":
    llm_thread = threading.Thread(target=handle_llm)
    llm_thread.start()

    handle_input()
    llm_thread.join()

    print("\n📜 Handoff Log:")
    for entry in handoff_log:
        print(" ", entry)

    print("\n🛑 Program ended.")
