"""Independent accounting for plain direct streams with alphabetic subword ports."""

import re
import subprocess
from collections import Counter
from itertools import chain, pairwise
from types import SimpleNamespace

import dialog_word_steps as w


def selection(batches, forms):
    pending = set(forms)
    if not pending:
        raise ValueError("empty lexical source")
    rows = []
    for i, q in enumerate(chain.from_iterable(batches)):
        if q in pending:
            rows.append(i)
            pending.remove(q)
        if not pending:
            break
    if pending:
        raise ValueError("vocabulary would depend on missing material")
    return "".join(f"{i}\n" for i in rows)


def pieces(s):
    # The studied alphabets have only ordinary text, punctuation and ASCII digits.
    return re.findall(r"[^\W\d_]+|.", s, flags=re.DOTALL)


def merge(ids, pair, token):
    seq = []
    i = 0
    while i < len(ids):
        if ids[i : i + 2] == pair:
            seq.append(token)
            i += 2
        else:
            seq.append(ids[i])
            i += 1
    return tuple(seq)


def sequence_count(batches, settings):
    if "--turns" not in settings:
        return sum(map(len, batches))
    cycle = tuple(map(int, settings[settings.index("--turns") + 1].split(",")))
    if min(cycle) < 1 or max(cycle) < 2:
        raise ValueError("invalid multi-turn schedule")
    total = 0
    for step, batch in enumerate(batches):
        count, rest = divmod(len(batch), cycle[step % len(cycle)])
        if rest:
            raise ValueError("incomplete multi-turn example")
        total += count
    return total


class Code:
    """Rebuild the direct vocabulary from selected training lines, with no test names."""

    def __init__(self, alphabet, merges, forms):
        self.vocab = list(alphabet)
        self.index = {s: i for i, s in enumerate(alphabet)}
        if not alphabet or len(self.index) != len(alphabet) or merges < 0:
            raise ValueError("invalid alphabet or merge count")
        freqs = Counter(
            word
            for q in forms
            for text in (q.prompt, q.answer)
            for word in pieces(text)
            if word.isalpha() and len(word) > 1
        )
        seq = {word: tuple(self.index[c] for c in word) for word in freqs}
        self.rules = []
        for _ in range(merges):
            counts = Counter()
            for word, ids in seq.items():
                for pair in pairwise(ids):
                    counts[pair] += freqs[word]
            if not counts or max(counts.values()) < 2:
                break
            a, b = min(counts, key=lambda k: (-counts[k], k))
            new = len(self.vocab)
            for word, indices in seq.items():
                seq[word] = merge(indices, (a, b), new)
            self.vocab.append(self.vocab[a] + self.vocab[b])
            self.rules.append(((a, b), new))
        self.cache = {}

    def unit(self, text, limit=None):
        key = text, limit
        if key not in self.cache:
            if limit is not None and (type(limit) is not int or limit < 0):
                raise ValueError("invalid number of merge rules")
            ids = tuple(self.index[c] for c in text)
            if len(ids) > 1:
                for pair, token in self.rules[:limit]:
                    ids = merge(ids, pair, token)
            self.cache[key] = ids
        return self.cache[key]

    def encode(self, text, limit=None):
        return list(chain.from_iterable(self.unit(u, limit) for u in pieces(text)))

    def decode(self, ids):
        if any(type(j) is not int or j < 0 or j >= len(self.vocab) for j in ids):
            raise ValueError("invalid port")
        return "".join(self.vocab[j] for j in ids)

    def usage(self, batches, limits=None):
        seq = chain.from_iterable(batches)
        if limits is None:
            docs = Counter((q, None) for q in seq)
        else:
            docs = Counter(zip(seq, map(int, limits.splitlines()), strict=True))
        usage = []
        for col in ("prompt", "answer"):
            units = Counter()
            for (q, cap), n in docs.items():
                for word in pieces(getattr(q, col)):
                    units[word, cap if col == "prompt" else None] += n
            counts = Counter()
            for (word, limit), n in units.items():
                for j in self.unit(word, limit):
                    counts[j] += n
            usage.append([counts[j] for j in range(len(self.vocab))])
        return usage

    def audit(self, record, batches, epochs, settings, selection_text, limits=None):
        corpus, plan = w.prepare(batches, epochs)
        if (
            record["train"] != w.sha(corpus)
            or record["plan"] != w.sha(plan)
            or record.get("limits") != (w.sha(limits) if limits is not None else None)
            or record.get("lexicon")
            != (w.sha(selection_text) if selection_text is not None else None)
        ):
            raise ValueError("changed texts, lessons or vocabulary rows")
        counts = self.usage(batches, limits)
        if (
            record["settings"] != settings
            or record["vocab"] != self.vocab
            or record["counts"] != counts
        ):
            raise ValueError("mismatched direct port assignment or usage")
        if (
            len(record["observations"]) != epochs
            or record["observations"][-1]["sha256"] != record["final"]
        ):
            raise ValueError("missing final graph")
        sequences = sequence_count(batches, settings)
        last = record["curve"][-1]
        if [int(last[k]) for k in ("targets", "transitions", "update")] != [
            sum(counts[1]),
            sum(map(sum, counts)) - sequences,
            len(batches),
        ]:
            raise ValueError("training token budget mismatch")
        if min(record["costs"][k] for k in ("cpu_s", "elapsed_s", "peak_rss_kib")) <= 0:
            raise ValueError("missing training costs")


def inventory(binary, root, alphabet, merges, words, code, *, variable=False):
    command = [
        binary,
        "corpus",
        root / "train.tsv",
        str(merges),
        "--alphabet",
        alphabet,
        *(["--lexicon", "vocab.txt"] if merges else []),
        *(["--prompt-merges", "limits.txt"] if variable else []),
        "--encode",
    ]
    out = subprocess.run(
        command,
        input="".join(word.encode().hex() + "\n" for word in words),
        check=True,
        capture_output=True,
        text=True,
    )
    vocab, encoded = out.stdout.split("--\n")
    counts = [[], []]
    names = []
    for j, line in enumerate(vocab.splitlines()):
        num, p, a, raw = line.split("\t")
        names.append(bytes.fromhex(raw).decode())
        if int(num) != j or min(int(p), int(a)) < 0:
            raise ValueError("invalid port inventory")
        counts[0].append(int(p))
        counts[1].append(int(a))
    if names != code.vocab:
        raise ValueError("vocabulary differs from training-row reconstruction")
    for word, line in zip(words, encoded.splitlines(), strict=True):
        if list(map(int, line.split(","))) != code.encode(word):
            raise ValueError("word segmentation differs")
    return {"vocab": names, "counts": counts}


def fingerprint(qs):
    return w.sha("".join(f"{q.prompt}\t{q.limit}\n" for q in qs))


def predict(binary, path, qs, code, wait, *, probe_input=None):
    options = SimpleNamespace(
        binary=binary,
        checkpoint=path,
        plain=True,
        device=None,
        label="plain-subwords",
        response_wait=wait,
        probe_input=probe_input,
    )
    d = w.engines.direct(options, qs)
    outputs = []
    for q, r in zip(qs, d.pop("records"), strict=True):
        if (
            r["stop"] != "length"
            or r["prompt_tokens"] != len(code.encode(q.prompt))
            or r["tokens"] != q.limit
            or code.decode(r["ids"]) != r["text"]
        ):
            raise ValueError("unexpected port count or rendering")
        outputs.append(r["ids"])
    d.update(ids=outputs, questions=fingerprint(qs))
    return d


def decode(obs, code, qs, engine, wait, *, probe_input=None):
    options = ["raw"]
    if probe_input is not None:
        kind, ports = probe_input
        options += ["--probe-input", kind, ",".join(map(str, ports))]
    if wait:
        options += ["--response-wait", str(wait)]
    if (
        obs["engine_sha256"] != engine
        or obs["questions"] != fingerprint(qs)
        or obs["options"] != options
    ):
        raise ValueError("changed binary, questions or timing")
    result = {}
    for q, ids in zip(qs, obs["ids"], strict=True):
        if len(ids) != q.limit or q.prompt in result or len(code.encode(q.answer)) != q.limit:
            raise ValueError("ambiguous probe or invalid length")
        result[q.prompt] = code.decode(ids)
    return result
