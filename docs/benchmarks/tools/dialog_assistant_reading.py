"""Short authentic answer-span exercises, from the pinned training partition only."""

import re
from functools import lru_cache

import dialog_assistant_examples as tasks
import german_reading as data
import german_years as years


def first_sentence(context):
    """Use complete body text. Skip section labels and short words ending in a dot."""
    for line in context.splitlines()[1:]:
        line = line.strip()
        if not line or line.startswith("="):
            continue
        first = re.split(r"(?:(?<=[^\W\d_]{3}\.)|(?<=[!?]))\s+(?=[A-ZÄÖÜ])", line, maxsplit=1)[
            0
        ].strip()
        if re.search(r"[.!?]$", first) and len(first.encode()) <= 224:
            return first
        break
    return None


def short_rows(records):
    # Rebuild the reserved year paragraphs without opening test.parquet.
    prior = list(years.select(records, set()))
    dev = set(sorted({r.context for r in prior}, key=lambda c: data.sha("NERVA-years-1/" + c))[:79])
    reserved = {r.question for r in prior if r.context in dev}
    for i, c, q, z in sorted(records, key=lambda r: data.sha("joint-assistant-v1/" + str(r[0]))):
        if c in dev or q in reserved:
            continue
        text = first_sentence(c)
        if not text:
            continue
        span = z["text"][0]
        a = span.strip()
        start = z["answer_start"][0]
        offset = c.index(text)
        q = q.strip()
        if not (
            1 <= len(a.encode()) <= 20
            and len(q.encode()) < 96
            and a.casefold() not in q.casefold()
            and a in text
            and start >= offset
            and start + len(span.rstrip()) <= offset + len(text)
            and not re.search(r"[\n\r\t]", text + q + a)
            and q.endswith("?")
        ):
            continue
        topic = c.splitlines()[0].strip().casefold()
        prompt = text + "\n" + q + " Antworte nur mit der genauen Textstelle."
        yield topic, text.casefold(), q.casefold(), tasks.Case(f"read-{i}", "read", prompt, a)


def split(rows, dev_count, train_count):
    topics = set()
    used = set()
    train = []
    dev = []
    for topic, sentence, question, item in rows:
        keys = {(0, sentence), (1, question), (2, item.answer.casefold())}
        if keys & used:
            continue
        if len(dev) < dev_count:
            dev.append(item)
            topics.add(topic)
        elif topic in topics:
            continue
        else:
            train.append(item)
        used.update(keys)
        if len(train) == train_count:
            break
    if len(train) != train_count or len(dev) != dev_count:
        raise ValueError("insufficient disjoint first sentences")
    return tuple(train), tuple(dev)


@lru_cache(maxsize=1)
def inventory(root):
    parts = split(short_rows(data.source(root, "train")), 64, 256)
    if tuple(map(tasks.digest, parts)) != (
        "5aa42b48187352537096519901136ce11395d43153daae86ab8e1a9d7c6fe1e4",
        "8b82826fc67685e5fb99272bb7f51f8771f7f167fad05b122fe8c515ee8d57ba",
    ):
        raise ValueError("the GermanQuAD panel changed")
    return parts


if __name__ == "__main__":
    import sys
    from pathlib import Path

    for rows in inventory(Path(sys.argv[1])):
        print(len(rows), tasks.digest(rows))
