import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage

load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemini-2.0-flash",
    google_api_key=os.getenv("GOOGLE_API_KEY"),
)

print("\n")

print("=" * 70)
print("PART 2: Context Fix — Structured Messages API")
print("=" * 70)

messages = [
    SystemMessage(content="You are a senior AI architect reviewing production systems."),
    HumanMessage(content="We are building an AI system for processing medical insurance claims."),
    HumanMessage(content="What are the main risks in this system?"),
]

resp3 = llm.invoke(messages)
print(f"\nResponse (with full context):\n{resp3.content}")

"""
Reflection:

1. Why did string-based invocation fail?
   Each llm.invoke(string) call is a stateless, independent HTTP request to
   the LLM provider. The model receives only the single string passed to it —
   no memory of prior calls exists. So when the second call asks about "this
   system", the model has no way to know which system we mean.

2. Why does message-based invocation work?
   The Messages API lets us bundle the entire conversation — system prompt,
   prior user messages, and even assistant replies — into a single structured
   request. The model sees everything at once and can reason across the full
   context, producing a coherent, domain-specific answer.

3. What would break in a production AI system if we ignore message history?
   - Follow-up questions would return generic or hallucinated answers.
   - Multi-step workflows (e.g., gather info → validate → decide) would lose
     state between steps, making the system unreliable.
   - Users would get inconsistent, contradictory responses across turns.
   - Any agent that needs to plan over multiple interactions would fail
     because each step would be unaware of prior steps.
   In short, without message history a production system cannot maintain a
   coherent conversation or execute multi-turn reasoning reliably.
"""
