"""Public map schema for Qwen's byte-level BPE. The grammar sees dimensions only.

Greedy decoding retains all '.' and '#' alternatives at every cell, including
endpoints. The original explicit UNKNOWN abstention remains available.
"""
from functools import lru_cache


class GridGrammar:
    def __init__(self, rows, columns):
        if not 2 <= rows <= 6 or rows != columns:
            raise ValueError("Unsupported public grid dimensions")
        parts = ["{", '"grid"', ":", "["]
        for i in range(rows):
            if i:
                parts.append(",")
            parts.append('"' + "X" * columns + '"')
        parts += ["]", "}"]
        self.pattern = "".join(parts)
        self.whitespace = {sum(map(len, parts[:i])) for i in range(len(parts))}
        self.initial = ("start", 0, 0)

    def complete(self, state):
        branch, pos, _ = state
        return (branch == "grid" and pos == len(self.pattern)) or (branch == "unknown" and pos == 7)

    @lru_cache(maxsize=262144)
    def step(self, state, word):
        if not word:
            return None
        branch, pos, spaces = state
        for c in word:
            if c in " \t\n\r" and spaces < 8 and (
                branch == "start" or branch == "grid" and pos in self.whitespace
            ):
                spaces += 1
                continue
            if branch == "start":
                branch = "unknown" if c == "U" else "grid"
            pattern = self.pattern if branch == "grid" else "UNKNOWN"
            if pos >= len(pattern):
                return None
            expect = pattern[pos]
            if (c not in ".#" if expect == "X" else c != expect):
                return None
            pos += 1
            spaces = 0
        return branch, pos, spaces


class TokenGrammar:
    def __init__(self, tokenizer, rows, columns, eos, pieces=None):
        self.grammar = GridGrammar(rows, columns)
        self.eos = tuple(eos if isinstance(eos, (tuple, list)) else [eos])
        self.pieces = pieces if pieces is not None else self.token_pieces(tokenizer)

    @staticmethod
    def token_pieces(tokenizer):
        # Qwen byte-level BPE's ASCII tokens concatenate verbatim when decoded.
        # UTF-8 fragments that decode to replacement characters cannot match.
        alphabet = set('{}[]":,grid.#UNKNOWN \t\n\r')
        special = set(tokenizer.all_special_ids)
        pieces = {}
        for start in range(0, len(tokenizer), 8192):
            ids = [[i] for i in range(start, min(start + 8192, len(tokenizer)))]
            decoded = tokenizer.backend_tokenizer.decode_batch(ids, skip_special_tokens=False)
            for (i,), word in zip(ids, decoded, strict=True):
                if i not in special and word and set(word) <= alphabet:
                    pieces[i] = word
        return pieces

    @lru_cache(maxsize=4096)
    def allowed(self, state):
        if self.grammar.complete(state):
            return self.eos
        ids = tuple(i for i, word in self.pieces.items() if self.grammar.step(state, word) is not None)
        if not ids:
            raise RuntimeError("No tokens admissible at public grammar state")
        return ids

    def callback(self, prompt_length):
        state = self.grammar.initial
        count = 0

        def allowed(batch, ids):
            nonlocal state, count
            if batch != 0 or len(ids) - prompt_length != count:
                raise RuntimeError("Expected single-example greedy token order")
            if count:
                word = self.pieces[int(ids[-1])]
                state = self.grammar.step(state, word)
                if state is None:
                    raise RuntimeError("Tokenizer selected a disallowed map token")
            count += 1
            return list(self.allowed(state))
        return allowed
