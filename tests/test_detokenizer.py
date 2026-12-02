import pytest
from transformers import AutoTokenizer
from forge.detokenizer import IncrementalDetokenizer


@pytest.fixture(scope="module")
def tokenizer():
    return AutoTokenizer.from_pretrained(
        "meta-llama/Llama-3.2-1B-Instruct", clean_up_tokenization_spaces=False
    )


@pytest.mark.parametrize("text", [
    "Hello, world!",
    "Hi 😀 how are you? 🎉👍",
    "नमस्ते दुनिया",
    "你好，世界",
    "Flags 🇮🇳🇯🇵 and family 👨‍👩‍👧",
])
def test_streamed_pieces_rebuild_text_without_replacement_char(tokenizer, text):
    ids = tokenizer.encode(text, add_special_tokens=False)
    detok = IncrementalDetokenizer(tokenizer)

    pieces = [detok.detokenize(i) for i in ids]

    assert "".join(pieces) == text
    assert not any("�" in p for p in pieces)
