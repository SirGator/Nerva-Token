"""Report normalized phrase overlap across the full Gutenberg documents."""

import argparse
from pathlib import Path

from prepare_gutenberg import BOOKS, SCALE_BOOKS, normalized_body


def phrases(text, width):
    words = text.split()
    return set(zip(*(words[index:] for index in range(width))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--scale", action="store_true")
    parser.add_argument("--words", type=int, default=16)
    args = parser.parse_args()
    if args.words < 1:
        parser.error("--words must be positive")

    entries = SCALE_BOOKS if args.scale else BOOKS
    held_out = {}
    for book, split in entries:
        if split != "train":
            raw = (args.source / f"pg{book}.raw").read_bytes()
            held_out[book] = (split, phrases(normalized_body(raw, book), args.words))

    print("ebook_a\tsplit_a\tebook_b\tsplit_b\tphrase_words\tshared_distinct_phrases")
    for book, split in entries:
        raw = (args.source / f"pg{book}.raw").read_bytes()
        source_phrases = (held_out[book][1] if book in held_out
                          else phrases(normalized_body(raw, book), args.words))
        for target, (target_split, target_phrases) in held_out.items():
            if split != target_split and (split == "train" or book < target):
                shared = len(source_phrases & target_phrases)
                print(book, split, target, target_split, args.words, shared, sep="\t")


if __name__ == "__main__":
    main()
