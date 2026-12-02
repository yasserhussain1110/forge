import torch
from forge.generate import sample

# Small hand-made vocabulary of 5 tokens (ids 0..4), deliberately not sorted.
# probs at T=1: id0 .126, id1 .563, id2 .028, id3 .207, id4 .076
LOGITS = torch.tensor([0.5, 2.0, -1.0, 1.0, 0.0])


def test_top_k_1_equals_greedy():
    greedy = sample(LOGITS, temperature=0, top_k=0, top_p=1)
    for seed in range(50):
        torch.manual_seed(seed)
        assert sample(LOGITS, temperature=1.5, top_k=1, top_p=1) == greedy


def test_fixed_seed_is_reproducible():
    def draw_many(seed):
        torch.manual_seed(seed)
        return [int(sample(LOGITS, temperature=1.0, top_k=0, top_p=1)) for _ in range(100)]

    assert draw_many(42) == draw_many(42)


def test_top_p_stays_inside_nucleus():
    # Sorted: id1 .563, id3 .207, id0 .126, id4 .076, id2 .028
    # Total before each: .000, .563, .770, .896, .972  -> with p=0.8 keep {1, 3, 0}
    nucleus = {0, 1, 3}
    torch.manual_seed(0)
    picks = {int(sample(LOGITS, temperature=1.0, top_k=0, top_p=0.8)) for _ in range(1000)}
    assert picks <= nucleus
