import os

from dotenv import load_dotenv
from groq import Groq

# Load GROQ_API_KEY from your .env file
load_dotenv()

client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

response = client.chat.completions.create(
    model="openai/gpt-oss-20b",
    messages=[
        {
            "role": "system",
            "content": "You are a concise, accurate AI assistant.",
        },
        {
            "role": "user",
            "content": "Explain why Mixture-of-Experts models are faster during inference.",
        },
    ],
    reasoning_effort="medium",  # Options: "low", "medium", "high"
    temperature=0.2,
    max_tokens=1024,
)

# Print the final answer
print(response.choices[0].message.content)

# Optional: inspect the model's step-by-step chain-of-thought reasoning
# print("\n--- Reasoning Trace ---")
# print(response.choices[0].message.reasoning)