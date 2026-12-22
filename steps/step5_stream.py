import ollama

MODEL = "llama3.2:3b"

messages = [
    {
        "role": "system",
        "content": "You are a friendly tutor who explains things in simple words, in at most three sentences.",
    }
]

print("Chatbot ready. Type 'quit' to exit.\n")

while True:
    user_input = input("You: ")

    if user_input.lower() == "quit":
        break

    messages.append({"role": "user", "content": user_input})

    stream = ollama.chat(model=MODEL, messages=messages, stream=True)

    print("Bot: ", end="", flush=True)
    reply = ""
    for chunk in stream:
        piece = chunk["message"]["content"]
        print(piece, end="", flush=True)
        reply += piece
    print("\n")

    messages.append({"role": "assistant", "content": reply})