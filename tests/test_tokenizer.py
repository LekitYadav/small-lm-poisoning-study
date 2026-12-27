import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tokenizer import BPETokenizer, get_stats, merge


def test_get_stats_counts_pairs():
    assert get_stats([1, 2, 1, 2]) == {(1, 2): 2, (2, 1): 1}


def test_merge_replaces_pair():
    assert merge([1, 2, 3, 1, 2], (1, 2), 99) == [99, 3, 99]


def test_round_trip():
    tok = BPETokenizer()
    tok.train("the cat sat on the mat. " * 30, vocab_size=300)
    for text in ["the cat", "hello world", "unseen words here!", ""]:
        assert tok.decode(tok.encode(text)) == text


def test_compression_shrinks_common_text():
    text = "the the the the the"
    tok = BPETokenizer()
    tok.train(text * 20, vocab_size=280)
    assert len(tok.encode(text)) < len(text.encode("utf-8"))


def test_save_load(tmp_path):
    tok = BPETokenizer()
    tok.train("abcabcabc " * 30, vocab_size=280)
    path = tmp_path / "tok.json"
    tok.save(path)
    loaded = BPETokenizer.load(path)
    assert loaded.encode("abcabc") == tok.encode("abcabc")
    assert loaded.decode(loaded.encode("abcabc")) == "abcabc"
