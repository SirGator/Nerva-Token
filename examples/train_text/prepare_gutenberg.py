"""Prepare the fixed Gutenberg prose splits from locally downloaded text files."""

import argparse
import hashlib
from pathlib import Path
import string

BOOKS = (
    (11, "train"), (12, "train"), (76, "train"),
    (514, "validation"), (55, "test"), (16, "test"),
)
SCALE_BOOKS = (*BOOKS, *((book, "train") for book in (84, 1342, 1661, 2701, 1228, 46)))
EXPANDED_BOOKS = (
    *SCALE_BOOKS,
    *((book, "train") for book in (
        2600, 174, 1400, 1184, 74, 45, 345, 36, 98,
        135, 205, 2376, 2680, 1497, 3207, 1232, 5827,
    )),
)


def add_corpus_options(parser):
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--scale", action="store_const", const=SCALE_BOOKS, dest="books",
                      help="include six additional training books")
    mode.add_argument("--expanded", action="store_const", const=EXPANDED_BOOKS, dest="books",
                      help="include the expanded training collection")
    parser.set_defaults(books=BOOKS)


ALPHABET = frozenset(string.ascii_lowercase + "0123456789 .,;:!?'-()")
TRANSLATION = str.maketrans(string.ascii_uppercase + "‘’", string.ascii_lowercase + "''")
EXCERPT_LENGTH = 16_000


def normalize(text):
    return " ".join(
        "".join(char if char in ALPHABET else " " for char in text.translate(TRANSLATION)).split()
    )


def normalized_body(raw, book):
    lines = raw.decode("utf-8-sig").splitlines()
    starts = [i for i, line in enumerate(lines) if line.startswith("*** START OF THE PROJECT GUTENBERG EBOOK")]
    ends = [i for i, line in enumerate(lines) if line.startswith("*** END OF THE PROJECT GUTENBERG EBOOK")]
    if len(starts) != 1 or len(ends) != 1 or starts[0] >= ends[0]:
        raise ValueError(f"Missing or ambiguous book markers in pg{book}.raw")
    return normalize("\n".join(lines[starts[0] + 1:ends[0]]))


def prepare(source, destination, books=BOOKS):
    destination.mkdir(parents=True, exist_ok=True)
    print("ebook\tsplit\traw_sha256\ttext_sha256\toffset\tcharacters")
    for book, split in books:
        raw = (source / f"pg{book}.raw").read_bytes()
        text = normalized_body(raw, book)
        offset = 0
        if split != "train":
            offset = text.index(" ", len(text) // 4) + 1
            text = text[offset:offset + EXCERPT_LENGTH]
            if len(text) != EXCERPT_LENGTH:
                raise ValueError(f"Excerpt exceeds available text in pg{book}.raw")
        payload = text.encode("ascii")
        (destination / f"pg{book}.txt").write_bytes(payload)
        print(book, split, hashlib.sha256(raw).hexdigest(),
              hashlib.sha256(payload).hexdigest(), offset, len(text), sep="\t")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    add_corpus_options(parser)
    args = parser.parse_args()
    prepare(args.source, args.destination, args.books)
