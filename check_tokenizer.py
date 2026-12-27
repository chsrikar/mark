"""Usage: python check_tokenizer.py path/to/tokenizer.json [folder_of_py_files]"""
import pathlib
import sys
import sysconfig

from tokenizers import Tokenizer

EXPECTED_VOCAB_SIZE = 16384
EXPECTED_SPECIAL_IDS = {
    "<|pad|>": 0,
    "<|unk|>": 1,
    "<|bos|>": 2,
    "<|eos|>": 3,
    "<|fim_prefix|>": 4,
    "<|fim_middle|>": 5,
    "<|fim_suffix|>": 6,
    "<|code|>": 7,
    "<|python|>": 8,
}


def check_tokenizer(tokenizer_path, py_folder=None):
    tok = Tokenizer.from_file(str(tokenizer_path))
    folder = pathlib.Path(py_folder if py_folder else sysconfig.get_paths()["stdlib"])
    files = sorted(folder.rglob("*.py"))[:20]
    assert files, f"no .py files in {folder}"

    vocab_size = tok.get_vocab_size()
    vocab_ok = vocab_size == EXPECTED_VOCAB_SIZE

    special_mismatches = {}
    for token, expected_id in EXPECTED_SPECIAL_IDS.items():
        actual_id = tok.token_to_id(token)
        if actual_id != expected_id:
            special_mismatches[token] = (expected_id, actual_id)

    unk_id = tok.token_to_id("<|unk|>")
    bad, chars, tokens, unk = [], 0, 0, 0
    for f in files:
        text = f.read_text(encoding="utf-8", errors="replace")
        ids = tok.encode(text).ids
        chars += len(text)
        tokens += len(ids)
        if unk_id is not None:
            unk += ids.count(unk_id)
        if tok.decode(ids, skip_special_tokens=False) != text:
            bad.append(f.name)

    sample = "def f(x):\n    if x:\n\treturn 'héllo ₹ 😀'\n"
    sample_ok = tok.decode(tok.encode(sample).ids, skip_special_tokens=False) == sample

    prompt_sample = "<|bos|>### Request\nWrite add(a, b)\n### Response\ndef add(a, b):\n    return a + b<|eos|>"
    prompt_ids = tok.encode(prompt_sample).ids
    prompt_ok = (
        prompt_ids[:1] == [EXPECTED_SPECIAL_IDS["<|bos|>"]]
        and prompt_ids[-1:] == [EXPECTED_SPECIAL_IDS["<|eos|>"]]
        and tok.decode(prompt_ids, skip_special_tokens=False) == prompt_sample
    )

    print(f"vocab size        : {vocab_size} (expected {EXPECTED_VOCAB_SIZE})")
    print(f"special IDs ok    : {not special_mismatches} {special_mismatches or ''}".rstrip())
    print(f"files checked     : {len(files)}")
    print(f"round-trip fails  : {len(bad)} {bad[:5]}")
    print(f"unknown tokens    : {unk}")
    print(f"chars per token   : {chars / max(tokens, 1):.2f}")
    print(f"tabs/unicode ok   : {sample_ok}")
    print(f"prompt format ok  : {prompt_ok}")

    return vocab_ok and not special_mismatches and not bad and unk == 0 and sample_ok and prompt_ok


def main():
    if len(sys.argv) < 2:
        print(__doc__.strip(), file=sys.stderr)
        sys.exit(2)
    py_folder = sys.argv[2] if len(sys.argv) > 2 else None
    ok = check_tokenizer(sys.argv[1], py_folder)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
