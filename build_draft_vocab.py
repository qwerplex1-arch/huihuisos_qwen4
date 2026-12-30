import json
import struct
from pathlib import Path

BASE = Path(r"A:\qwen4-turbo")
TOK_PATH = BASE / "tokenizer" / "tokenizer.json"
OUT_DIR = BASE / "profiles"


def bytes_to_unicode():
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(2**8):
        if b not in bs:
            bs.append(b)
            cs.append(2**8 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


def build():
    tok = json.load(open(TOK_PATH, encoding="utf-8"))
    vocab = tok["model"]["vocab"]
    added = tok.get("added_tokens", [])
    u2b = {v: k for k, v in bytes_to_unicode().items()}

    def decode_piece(p: str) -> str:
        try:
            bs = bytes(u2b[c] for c in p if c in u2b)
            return bs.decode("utf-8", errors="replace")
        except Exception:
            return p

    must_have = set()
    for t in added:
        tid = int(t["id"])
        if 0 <= tid < 248320:
            must_have.add(tid)
    # Keep first 512 byte-level / core tokens unconditionally
    for tid in range(512):
        must_have.add(tid)

    cyr_ids = []
    ascii_ids = []
    sym_ids = []

    for p, tid in vocab.items():
        tid = int(tid)
        if tid in must_have:
            continue
        s = decode_piece(p)
        has_cjk = any(
            0x4E00 <= ord(c) <= 0x9FFF
            or 0x3400 <= ord(c) <= 0x4DBF
            or 0x3000 <= ord(c) <= 0x30FF
            or 0xAC00 <= ord(c) <= 0xD7AF
            for c in s
        )
        if has_cjk:
            continue
        has_cyr = any(0x0400 <= ord(c) <= 0x04FF for c in s)
        if has_cyr:
            cyr_ids.append(tid)
        elif all(ord(c) < 128 for c in s):
            ascii_ids.append(tid)
        elif all(
            ord(c) < 0x0250
            or (0x2000 <= ord(c) <= 0x27BF)
            or (0x0370 <= ord(c) <= 0x03FF)
            for c in s
        ):
            sym_ids.append(tid)

    # Lower token ID in BPE = merged earlier = higher corpus frequency
    cyr_ids.sort()
    ascii_ids.sort()
    sym_ids.sort()

    configs = [
        ("draft_vocab_en_ru_58k.bin", 37000, len(cyr_ids), 2500),
        ("draft_vocab_en_ru_96k.bin", 72000, len(cyr_ids), 5000),
    ]

    for fname, n_ascii, n_cyr, n_sym in configs:
        ids = sorted(
            must_have
            | set(ascii_ids[:n_ascii])
            | set(cyr_ids[:n_cyr])
            | set(sym_ids[:n_sym])
        )
        out = OUT_DIR / fname
        out.write_bytes(struct.pack(f"<{len(ids)}i", *ids))
        print(f"Wrote {out} ({len(ids)} tokens, {out.stat().st_size} bytes)")


if __name__ == "__main__":
    build()
