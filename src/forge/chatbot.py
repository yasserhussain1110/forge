from forge.model import load_llama
from transformers import AutoTokenizer
import torch
from forge.generate import generate, generate_stream
from forge.detokenizer import IncrementalDetokenizer
from huggingface_hub import hf_hub_download
import json
import threading
lock = threading.Lock()

model_id = "meta-llama/Llama-3.2-1B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(model_id, clean_up_tokenization_spaces=False)

llama = load_llama(500)

with open(hf_hub_download(model_id, "generation_config.json")) as f:
        config = json.load(f)

class Chatbot:
    def __init__(self):
        pass

    def run(self, message):
        messages = [{"role": "user", "content": message}]
        tokenized_chat = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors="pt")
        input_tokens = tokenized_chat["input_ids"][0].to("cuda")
        with lock, torch.no_grad():
            response, finish_reason = generate(llama, input_tokens, config["eos_token_id"], max_tokens=256)
            text = tokenizer.decode(response, skip_special_tokens=True)
            return text

    def run(self, messages, max_tokens, temperature, top_p):
        tokenized_chat = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors="pt")
        input_tokens = tokenized_chat["input_ids"][0].to("cuda")
        prompt_token_length = len(input_tokens)
        with lock, torch.no_grad():
            response_tokens, response_token_length, finish_reason = generate(
                llama, input_tokens, config["eos_token_id"], max_tokens, temperature, top_p=top_p)
            text = tokenizer.decode(response_tokens[prompt_token_length:], skip_special_tokens=True)
            return text, response_token_length - prompt_token_length, prompt_token_length, finish_reason

    def run_stream(self, messages, max_tokens, temperature, top_p):
            detok = IncrementalDetokenizer(tokenizer)
            tokenized_chat = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors="pt")
            input_tokens = tokenized_chat["input_ids"][0].to("cuda")
            count = 0
            def on_token(t):
                 nonlocal count
                 count += 1
                 return detok.detokenize(t)
            with lock, torch.no_grad():
                yield from generate_stream(
                    llama, input_tokens, config["eos_token_id"], max_tokens, temperature, top_p=top_p, on_token=on_token)
            yield {"prompt_tokens": len(input_tokens), "completion_tokens": count}
