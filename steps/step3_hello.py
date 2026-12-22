import ollama

response = ollama.chat(
    model="llama3.2:3b",
    messages=[
        {"role": "user", "content": "What is an API? Explain in two lines."}
    ],
)

print(response["message"]["content"])