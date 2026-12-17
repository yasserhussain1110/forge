from openai import AsyncOpenAI
import asyncio
import time

async def bench(url):
    prompt = "Write a 200-word story about a lighthouse"
    model = "meta-llama/Llama-3.2-1B-Instruct"
    client = AsyncOpenAI(base_url=url, api_key="none")
    start = time.perf_counter()
    stream = await client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=128,
        temperature=0,
        top_p=1,
        seed=0,
        stream=True,
        stream_options={"include_usage": True}
    )
    ttft = None
    async for chunk in stream:
        if chunk.choices and ttft is None:
            ttft = time.perf_counter() - start
        if chunk.usage:
            tokens = chunk.usage.completion_tokens
    e2e = time.perf_counter() - start
    tpot = (e2e - ttft) / (tokens - 1) if tokens > 1 else 0.0
    print(f"  TTFT {ttft * 1000}")
    print(f"  TPOT {tpot * 1000}")
    print(f"  E2E  {e2e * 1000}")

def bench_vllm():
    url = "http://localhost:8001/v1"
    asyncio.run(bench(url))

def bench_forge():
    url = "http://localhost:8000/v1"
    asyncio.run(bench(url))

if __name__ == '__main__':
    # bench_vllm()
    bench_forge()
