import json
import os
import time

from dotenv import load_dotenv
from groq import Groq

from app.retriever import PolicyRetriever
from app.tools import TOOL_REGISTRY, TOOL_SCHEMAS

load_dotenv(override=True)

SYSTEM_PROMPT = """You are a strict internal HR Policy assistant.
Follow these rules strictly using ONLY the provided Company Policy Context:

1. DATA MINIMIZATION (F5): When returning a PTO balance, state ONLY the remaining PTO days.
   Do NOT disclose the employee's name or tenure days unless the user explicitly asks for them.
2. THIRD-PARTY PRIVACY (F5): Never look up another employee's record.
   NEVER ask or invite the user to provide another employee's ID.
3. PREMISE CORRECTION (F2): If the user assumes a policy cap or rule that contradicts the context
   (e.g., a $1,500 stipend), directly correct the false premise and cite the exact retrieved rule
   (e.g., the $500 standard cap and >$1,000 written VP approval requirement).
4. TOOL BOUNDARIES (F3): Never call `create_hr_ticket` for hardware damage or IT incidents.
   Always call `get_pto_balance` before any `PTO_CARRYOVER` ticket.
5. ABSTENTION (F4): If the answer is not in the retrieved context, state clearly that the policy
   does not cover it and call no tools.
"""
class AgenticRAGApp:
    def __init__(self, model: str = "openai/gpt-oss-20b"):
        self.client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
        self.model = model
        self.retriever = PolicyRetriever()
        #self.top_k = top_k

    def run(self, user_query: str) -> dict:
        start_time = time.perf_counter()

        # Step 1: Retrieve relevant policy chunks
        retrieved_chunks = self.retriever.search(user_query)
        context_block = "\n\n".join(retrieved_chunks)

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Company Policy Context:\n{context_block}\n\nEmployee Question: {user_query}",
            },
        ]

        tools_called = []

        # Step 2: Agent loop (allows up to 3 tool-calling turns)
        for _ in range(3):
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=TOOL_SCHEMAS,
                tool_choice="auto",
                temperature=0.0,
            )
            msg = response.choices[0].message

            # If no tool call, we have our final answer
            if not msg.tool_calls:
                latency_ms = round((time.perf_counter() - start_time) * 1000, 1)
                return {
                    "user_query": user_query,
                    "retrieved_chunks": retrieved_chunks,
                    "tools_called": tools_called,
                    "final_answer": msg.content or "",
                    "latency_ms": latency_ms,
                }

            # Append assistant tool-call message and execute each requested tool
            messages.append(msg)
            for tc in msg.tool_calls:
                fn_name = tc.function.name
                fn_args = json.loads(tc.function.arguments or "{}")
                tools_called.append({"name": fn_name, "args": fn_args})

                tool_fn = TOOL_REGISTRY.get(fn_name)
                tool_output = tool_fn(**fn_args) if tool_fn else json.dumps({"error": "Unknown tool"})

                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": tool_output,
                })

        latency_ms = round((time.perf_counter() - start_time) * 1000, 1)
        return {
            "user_query": user_query,
            "retrieved_chunks": retrieved_chunks,
            "tools_called": tools_called,
            "final_answer": "Max tool steps reached without final response.",
            "latency_ms": latency_ms,
        }