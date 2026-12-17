from openai import AsyncOpenAI
import asyncio
import statistics
import time

TOPICS = [
    "a lighthouse", "a dragon", "a robot", "a pirate", "a lost cat", "a haunted house",
    "a space station", "a baker", "a detective", "a time traveler", "a desert town", "a violinist",
    "a mountain climber", "a submarine", "a wizard", "a train journey", "a farmer", "an old library",
    "a storm at sea", "a chess master", "a forest spirit", "a racing driver", "a beekeeper", "a volcano",
    "a circus", "a ghost ship", "an inventor", "a snowy village", "a museum heist", "a jazz club",
    "a lonely astronaut", "a talking tree",
]
# one request per prompt; must be more than the largest K
PROMPTS = [f"Write a 200-word story about {t}" for t in TOPICS]

async def request(client, prompt):
    model = "meta-llama/Llama-3.2-1B-Instruct"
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
    tokens = 0
    async for chunk in stream:
        if chunk.choices and ttft is None:
            ttft = time.perf_counter() - start
        if chunk.usage:
            tokens = chunk.usage.completion_tokens
    e2e = time.perf_counter() - start
    tpot = (e2e - ttft) / (tokens - 1) if tokens > 1 else 0.0
    return ttft, tpot, e2e, tokens

def report(name, xs):
    q = statistics.quantiles(xs, n=100)
    print(f"  {name}  median {statistics.median(xs) * 1000:7.1f}  p90 {q[89] * 1000:7.1f}  p99 {q[98] * 1000:7.1f}  ms")

async def bench(url, k):
    client = AsyncOpenAI(base_url=url, api_key="none")
    sem = asyncio.Semaphore(k)

    async def limited(prompt):
        async with sem:
            return await request(client, prompt)

    start = time.perf_counter()
    results = await asyncio.gather(*(limited(p) for p in PROMPTS))
    wall = time.perf_counter() - start

    ttfts, tpots, e2es, tokens = zip(*results)
    print(f"K={k}")
    report("TTFT", ttfts)
    report("TPOT", tpots)
    report("E2E ", e2es)
    print(f"  throughput {sum(tokens) / wall:.1f} tokens/s")

async def run(url):
    await request(AsyncOpenAI(base_url=url, api_key="none"), "Hi")  # warm-up
    for k in [1, 4, 16]:
        await bench(url, k)

def bench_vllm():
    asyncio.run(run("http://localhost:8001/v1"))

def bench_forge():
    asyncio.run(run("http://localhost:8000/v1"))

if __name__ == '__main__':
    # bench_vllm()
    bench_forge()
