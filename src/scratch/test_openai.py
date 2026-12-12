from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="dummy")

resp = client.chat.completions.create(
    model="forge",
    messages=[{"role": "user", "content": "hi"}],
    max_tokens=50,
    temperature=0.7,
    top_p=0.9,
    seed=42,
    stream=False
)
print(resp.choices[0].message.content)
