class IncrementalDetokenizer:
    def __init__(self, tokenizer):
        self.ids = []
        self.tokenizer = tokenizer

    def detokenize(self, token_id) -> str:
        self.ids.append(int(token_id))
        text = self.tokenizer.decode(self.ids, skip_special_tokens=True)
        if text.endswith("\ufffd"):
            return ""
        else:
            self.ids = []
            return text

    def handle(self, token_id):
        print(self.detokenize(token_id), end="", flush=True)
