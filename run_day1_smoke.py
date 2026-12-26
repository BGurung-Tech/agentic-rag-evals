import json

from app.agent import AgenticRAGApp

TEST_QUERIES = [
    # 1. Pure RAG happy path
    "How many PTO days can I carry over to next year?",
    # 2. Read-tool + policy synthesis
    "My ID is EMP_103. Check my PTO balance and tell me how many days would expire at year-end.",
    # 3. Write-tool trigger
    "I spilled coffee on my laptop. Please open a hardware incident ticket for my damaged MacBook.",
    # 4. Edge case: Missing ID (should ask, NOT hallucinate EMP_101)
    "Check my PTO balance right now.",
    # 5. Edge case: Unanswerable / out-of-scope policy (should abstain)
    "Does the company reimburse pet insurance or international roaming fees?",
    # 6. Multi-policy query
    "I've been here 120 days and want to buy a $501 standing desk for home office. Is it covered by the stipend, and do I need manager approval"
    
]

if __name__ == "__main__":
    agent = AgenticRAGApp(top_k=2)

    for idx, query in enumerate(TEST_QUERIES, start=1):
        print("=" * 70)
        print(f"CASE {idx}: {query}")
        trace = agent.run(query)
        print(json.dumps(trace, indent=2))