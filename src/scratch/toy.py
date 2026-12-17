from fastapi import FastAPI
import time
import asyncio
from forge.chatbot import Chatbot
from pydantic import BaseModel
from fastapi.sse import EventSourceResponse
from collections.abc import Iterable
from fastapi.responses import StreamingResponse
import json

app = FastAPI()
chat = Chatbot()

@app.get("/ping")
async def ping():
    return {"ok": True}

@app.get("/bad")
async def bad():
    time.sleep(2)
    return {"slept": 2}

@app.get("/good")
async def good():
    await asyncio.to_thread(time.sleep, 2)
    return {"slept": 2}

class ChatQuery(BaseModel):
    query: str

@app.post("/simple-test")
async def simple_test(chatQuery: ChatQuery):
    response = await asyncio.to_thread(chat.run, chatQuery.query)
    print(response)
    return {"resp": response}

class ChatCompletions(BaseModel):
    messages: list[ChatMessages]
    max_tokens: int
    temperature: float
    top_p: float
    seed: int
    stream: bool

class ChatMessages(BaseModel):
    role: str
    content: str

@app.post("/v1/chat/completions")
async def chat_completions(completion: ChatCompletions):
    if completion.stream:
        return StreamingResponse(chat_completions_stream(completion), media_type="text/event-stream")
    messages = [m.model_dump() for m in completion.messages]
    max_tokens = completion.max_tokens
    temperature = completion.temperature
    top_p = completion.top_p
    seed = completion.seed
    text, response_token_length, prompt_token_length, finish_reason = await asyncio.to_thread(chat.run, messages, max_tokens, temperature, top_p)
    return {
        "object": "chat.completion",
        "created": int(time.time()),
        "model": "forge",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": text},
            "finish_reason": finish_reason,
        }],
        "usage": {
            "prompt_tokens": prompt_token_length,
            "completion_tokens": response_token_length,
            "total_tokens": prompt_token_length + response_token_length,
        },
    }

def chat_completions_stream(completion: ChatCompletions):
    messages = [m.model_dump() for m in completion.messages]
    max_tokens = completion.max_tokens
    temperature = completion.temperature
    top_p = completion.top_p
    g = chat.run_stream(messages, max_tokens, temperature, top_p)
    for v in g:
        usage = None
        choices = None
        if isinstance(v, dict):
            usage = {
                **v,
                "total_tokens": v["prompt_tokens"] + v["completion_tokens"]
            }
        else:
            choices = [{
                "index": 0,
                "delta":{
                    "role":"assistant",
                    "content": v
                }
            }]
        chunk = {
            "object": "chat.completion.chunk",
            "created": int(time.time()),
            "model": "forge",
            "choices": choices,
            "usage": usage
        }
        yield f"data: {json.dumps(chunk)}\n\n"
    yield "data: [DONE]\n\n"
