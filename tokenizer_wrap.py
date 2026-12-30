from pathlib import Path
from typing import Iterator
from tokenizers import Tokenizer

DEFAULT_TOKENIZER_PATH = Path(r"A:\qwen4-turbo\tokenizer\tokenizer.json")

EOS_ID = 248044       # <|endoftext|>
IM_START_ID = 248045  # <|im_start|>
IM_END_ID = 248046    # <|im_end|>
THINK_OPEN_ID = 248068   # <think>
THINK_CLOSE_ID = 248069  # </think>
VISION_START_ID = 248053 # <|vision_start|>
VISION_END_ID = 248054   # <|vision_end|>
IMAGE_PAD_ID = 248056    # <|image_pad|>

STOP_IDS = {EOS_ID, IM_END_ID}


class Qwen4Tokenizer:
    def __init__(self, path: Path | str = DEFAULT_TOKENIZER_PATH):
        self.tok = Tokenizer.from_file(str(path))
        self.eos_id = self.tok.token_to_id("<|endoftext|>") or EOS_ID
        self.im_end_id = self.tok.token_to_id("<|im_end|>") or IM_END_ID
        self.think_open_id = self.tok.token_to_id("<think>") or THINK_OPEN_ID
        self.think_close_id = self.tok.token_to_id("</think>") or THINK_CLOSE_ID
        self.vision_start_id = self.tok.token_to_id("<|vision_start|>") or VISION_START_ID
        self.vision_end_id = self.tok.token_to_id("<|vision_end|>") or VISION_END_ID
        self.image_pad_id = self.tok.token_to_id("<|image_pad|>") or IMAGE_PAD_ID
        self.stop_ids = {self.eos_id, self.im_end_id}

    def build_prompt_and_images(
        self,
        messages: list[dict],
        enable_thinking: bool = False,
        add_generation_prompt: bool = True,
    ) -> tuple[str, list[str]]:
        parts: list[str] = []
        images: list[str] = []
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if isinstance(content, list):
                segments: list[str] = []
                for item in content:
                    if isinstance(item, str):
                        segments.append(item)
                    elif isinstance(item, dict):
                        itype = item.get("type")
                        if itype == "text":
                            segments.append(str(item.get("text", "")))
                        elif itype in ("image_url", "input_image"):
                            img_val = item.get("image_url")
                            url = img_val.get("url", "") if isinstance(img_val, dict) else (img_val or "")
                            if url:
                                images.append(str(url))
                                segments.append("<|vision_start|><|image_pad|><|vision_end|>")
                content = "\n".join(segments)
            parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")

        if add_generation_prompt:
            if enable_thinking:
                parts.append("<|im_start|>assistant\n<think>\n")
            else:
                parts.append("<|im_start|>assistant\n<think>\n</think>\n")
        return "".join(parts), images

    def build_prompt(
        self,
        messages: list[dict],
        enable_thinking: bool = False,
        add_generation_prompt: bool = True,
    ) -> str:
        prompt, _ = self.build_prompt_and_images(
            messages,
            enable_thinking=enable_thinking,
            add_generation_prompt=add_generation_prompt,
        )
        return prompt

    def expand_image_pads(self, prompt_ids: list[int], token_counts: list[int]) -> list[int]:
        pad_id = self.image_pad_id
        found = sum(1 for tid in prompt_ids if tid == pad_id)
        if found != len(token_counts):
            raise ValueError(
                f"Image placeholder count mismatch: {found} <|image_pad|> tokens vs {len(token_counts)} images"
            )
        out: list[int] = []
        img_idx = 0
        for tid in prompt_ids:
            if tid == pad_id:
                cnt = int(token_counts[img_idx])
                img_idx += 1
                if cnt > 0:
                    out.extend([pad_id] * cnt)
            else:
                out.append(tid)
        return out

    def encode(self, text: str) -> list[int]:
        return self.tok.encode(text).ids

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return self.tok.decode(ids, skip_special_tokens=skip_special_tokens)


class StreamingDetokenizer:
    """Incremental UTF-8-safe detokenizer for Cyrillic/CJK/emoji multi-token chars."""

    def __init__(self, tokenizer: Qwen4Tokenizer):
        self.tok = tokenizer
        self.pending: list[int] = []
        self.emitted_text: str = ""

    def push(self, token_id: int) -> str:
        if token_id in self.tok.stop_ids:
            return ""
        self.pending.append(token_id)
        full = self.tok.decode(self.pending, skip_special_tokens=True)
        # If decoding ends with Unicode replacement char, wait for next token(s)
        if full.endswith("\ufffd"):
            return ""
        # Check prefix continuity
        if full.startswith(self.emitted_text):
            delta = full[len(self.emitted_text):]
            self.emitted_text = full
            # Keep context bounded while staying safe across multi-byte boundaries
            if len(self.pending) > 32 and not delta.endswith(" "):
                self.pending = self.pending[-16:]
                self.emitted_text = self.tok.decode(self.pending, skip_special_tokens=True)
            return delta
        # Fallback if decode window shifted
        delta = self.tok.decode([token_id], skip_special_tokens=True)
        if "\ufffd" in delta:
            return ""
        self.emitted_text = full
        return delta

    def flush(self) -> str:
        if not self.pending:
            return ""
        full = self.tok.decode(self.pending, skip_special_tokens=True)
        if full.startswith(self.emitted_text):
            delta = full[len(self.emitted_text):]
        else:
            delta = ""
        self.pending.clear()
        self.emitted_text = ""
        return delta.replace("\ufffd", "")


class ThinkStreamSplitter:
    """Splits streamed token deltas into ('reasoning', txt) and ('content', txt)."""

    def __init__(self, start_in_thinking: bool = False):
        self.in_think = start_in_thinking
        self.buf = ""
        self._open_tag = "<think>"
        self._close_tag = "</think>"

    def push(self, text: str) -> Iterator[tuple[str, str]]:
        if not text:
            return
        self.buf += text
        while self.buf:
            if self.in_think:
                idx = self.buf.find(self._close_tag)
                if idx != -1:
                    if idx > 0:
                        yield ("reasoning", self.buf[:idx])
                    self.buf = self.buf[idx + len(self._close_tag):].lstrip("\n")
                    self.in_think = False
                    continue
                # Hold back possible partial closing tag
                hold = _partial_suffix_len(self.buf, self._close_tag)
                if hold > 0:
                    emit = self.buf[:-hold]
                    self.buf = self.buf[-hold:]
                    if emit:
                        yield ("reasoning", emit)
                    return
                yield ("reasoning", self.buf)
                self.buf = ""
            else:
                idx = self.buf.find(self._open_tag)
                if idx != -1:
                    if idx > 0:
                        yield ("content", self.buf[:idx])
                    self.buf = self.buf[idx + len(self._open_tag):].lstrip("\n")
                    self.in_think = True
                    continue
                hold = _partial_suffix_len(self.buf, self._open_tag)
                if hold > 0:
                    emit = self.buf[:-hold]
                    self.buf = self.buf[-hold:]
                    if emit:
                        yield ("content", emit)
                    return
                yield ("content", self.buf)
                self.buf = ""

    def flush(self) -> Iterator[tuple[str, str]]:
        if self.buf:
            kind = "reasoning" if self.in_think else "content"
            out = self.buf
            self.buf = ""
            yield (kind, out)


def _partial_suffix_len(text: str, tag: str) -> int:
    max_k = min(len(text), len(tag) - 1)
    for k in range(max_k, 0, -1):
        if text.endswith(tag[:k]):
            return k
    return 0


class StopStringFilter:
    """Buffers tail up to len(longest_stop)-1 to cleanly cut on stop strings."""

    def __init__(self, stops: list[str] | None):
        self.stops = [s for s in (stops or []) if s]
        self.max_len = max((len(s) for s in self.stops), default=0)
        self.buf = ""
        self.triggered = False

    def push(self, chunk: str) -> str:
        if not self.stops or self.triggered:
            return chunk if not self.triggered else ""
        self.buf += chunk
        earliest = -1
        for s in self.stops:
            i = self.buf.find(s)
            if i != -1 and (earliest == -1 or i < earliest):
                earliest = i
        if earliest != -1:
            self.triggered = True
            out = self.buf[:earliest]
            self.buf = ""
            return out
        hold = max(0, self.max_len - 1)
        if len(self.buf) <= hold:
            return ""
        emit_len = len(self.buf) - hold
        out = self.buf[:emit_len]
        self.buf = self.buf[emit_len:]
        return out

    def flush(self) -> str:
        if self.triggered:
            return ""
        out = self.buf
        self.buf = ""
        return out
