from groq import Groq

client = Groq(api_key="Your_GROQ_API_KEY_Here")  # Replace with your actual API key
response = client.chat.completions.create(
    model="llama-3.1-8b-instant",
    messages=[{"role": "user", "content": "Say hello in one sentence"}]
)
print(response.choices[0].message.content)