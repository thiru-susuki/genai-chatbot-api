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

    messages.append({"role": "user", "content": user_input}) # remembers wat the user talked

    response = ollama.chat(model=MODEL, messages=messages)
    reply = response["message"]["content"]

    messages.append({"role": "assistant", "content": reply}) # remembers what it gaves in the past messages

    print("Bot:", reply, "\n")