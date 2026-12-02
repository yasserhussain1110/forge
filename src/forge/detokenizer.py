class IncrementalDetokenizer:
    def __init__(self, tokenizer):
        self.ids = []
        self.printed = 0
        self.tokenizer = tokenizer

    def add(self, token_id) -> str:
        self.ids.append(int(token_id))
        text = self.tokenizer.decode(self.ids, skip_special_tokens=True)
        if text.endswith("\ufffd"):
            return ""
        else:
            new = text[self.printed:]
            self.printed = len(text)
            return new