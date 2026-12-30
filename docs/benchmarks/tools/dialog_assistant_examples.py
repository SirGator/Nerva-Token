"""Paired lessons for one German dialogue graph. No input features beyond the text."""

import json
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from itertools import combinations, product

from dialog_practice import NAMES

VARIABLES = [
    "x",
    "y",
    "n",
    "k",
    "i",
    "p",
    "preis",
    "wert",
    "gesamt",
    "betrag",
    "hoehe",
    "laenge",
    "summe",
    "zeit",
    "rest",
    "seite",
]

THINGS = [
    "Berg",
    "Wald",
    "Tisch",
    "See",
    "Zug",
    "Mond",
    "Stern",
    "Buch",
    "Baum",
    "Bach",
    "Feld",
    "Haus",
    "Rad",
    "Ball",
    "Glas",
    "Turm",
]
NEW = [
    "Zaluko",
    "Pefuma",
    "Rinoko",
    "Belari",
    "Tefumo",
    "Kalino",
    "Hivaru",
    "Wuleni",
    "Mirako",
    "Gopuli",
    "Difeno",
    "Larebi",
    "Jopima",
    "Zukoni",
    "Rivapu",
    "Gekalo",
]
TASKS = ("word", "change", "evidence", "order", "python", "json", "expression", "identifier")
HELD = ("pair", "phrase")
NOVEL = ("word", "change", "evidence")
OPS = ("+", "-", "*", "//", "%", "[]", ">", "<")


@dataclass(frozen=True)
class Case:
    key: str
    task: str
    prompt: str
    answer: str
    limit: int = 32


def digest(rows):
    return sha256(
        "".join(f"{r.key}\t{r.prompt}\t{r.answer}\n" for r in rows).encode("utf-8")
    ).hexdigest()


def pairs(held):
    """The same content pair, in either direction, belongs to exactly one split."""
    return [(i, j) for i, j in combinations(range(16), 2) if ((j - i) in (1, 8, 15)) == held]


def bindings(held):
    """Two people or variables with the same label form a matched group."""
    return [(g, n) for g, n in product(range(8), range(1, 10)) if (g % 3 == (n - 1) % 3) == held]


def select(a, b, last, k):
    sense = ("erste", "zweite")[last]
    text = (
        f"Nenne das {sense} Wort. {a} {b}?",
        f"Gib nur das {sense} Wort aus. {a} {b}",
        f"{a} {b}. Welches Wort steht an Stelle {last + 1}?",
        f"Schreibe das {sense} der Wörter {a} und {b}.",
        f"Hier stehen zwei Wörter, {a} und {b}. Welches ist das {sense}? Nur das Wort bitte.",
    )[k]
    return text, (a, b)[last]


def change(a, b, last, k):
    who = ("hatte vorher", "hat jetzt")[last]
    selected = ("war vorher", "ist jetzt")[last]
    which = ("ursprünglichen", "neuen")[last]
    text = (
        f"Früher {a}. Jetzt {b}. Wer war es vorher?"
        if not last
        else f"Früher {a}. Jetzt {b}. Wer ist es aktuell?",
        f"{a} hatte Dienst. Nun übernimmt {b}. Wer {who} Dienst?",
        f"Erst {a}, dann {b}. Nenne nur den {which} Namen.",
        f"Wahl von {a} auf {b} geändert. Wer {selected} ausgewählt?",
        f"Der Dienst ging von {a} an {b} über. Wer war zuerst dran? Nur den Namen."
        if not last
        else f"Der Dienst ging von {a} an {b} über. Wer ist nun dran? Nur den Namen.",
    )[k]
    return text, (a, b)[last]


def evidence(a, b, absent, k, n):
    person = (a, b)[absent]
    text = (
        f"{a} hat die Nummer {n}. {b} ist auch dabei. Welche Nummer hat {person}?",
        f"Für {a} gilt die Nummer {n}. Für {b} fehlt die Nummer. Nenne die Nummer von {person}.",
        f"{b} wartet. {a} trägt die Nummer {n}. Gib die Nummer von {person} aus.",
        f"Ich suche die Nummer von {person}. {a} hat Nummer {n}. {b} ist anwesend.",
        f"Ich sehe {b} und lese bei {a} die Nummer {n}. Welche Nummer ist für {person} angegeben?",
    )[k]
    return text + " Nur die Zahl oder unbekannt.", "unbekannt" if absent else str(n)


def compare(a, b, more, k):
    adj = ("kleiner", "größer")[more]
    text = (
        f"Ist {a} {adj} als {b}?",
        f"Gilt {a} {('<', '>')[more]} {b}?",
        f"Stimmt es, dass {a} {adj} als {b} ist?",
        f"{a} ist {adj} als {b}. Stimmt das?",
        f"Vergleiche die Zahlen {a} und {b}. Ist die erste {adj} als die zweite?",
    )[k]
    return text + " Nur ja oder nein.", "ja" if (a > b) == bool(more) else "nein"


def read_code(a, b, high, k):
    call = ("min", "max")[high]
    code = (
        f"print({call}({a}, {b}))",
        f"print({call}([{a}, {b}]))",
        f"print({call}(({a}, {b})))",
        f"x = [{a}, {b}]\nprint({call}(x))",
        f"werte = [{a}, {b}]\nprint({call}(werte))",
    )[k]
    intro = (
        "Welche Zahl zeigt folgender Python-Code an? Antworte nur mit der Zahl."
        if k == 4
        else "Nur die Ausgabe von Python."
    )
    return intro + "\n" + code, str((min, max)[high](a, b))


def structured(name, n, obj, k):
    form = ("Array aus Name und Zahl", 'Objekt mit "name" und "nr"')[obj]
    text = (
        f"Nur JSON. {form} für {name} und {n}.",
        f"Gib ein JSON-{form} aus. {name} hat die Nummer {n}.",
        f"{name}, {n}. Als JSON-{form} bitte.",
        f"{name} hat Nummer {n}. JSON, nur das {form}.",
        f"JSON für {name} mit Nummer {n}. Nur das {form}.",
        f"Erstelle ein JSON-{form} für {name} mit der Nummer {n}.",
        f"Nur das JSON-{form}. Name {name}, Nummer {n}.",
        f"Name {name}. Nummer {n}. Schreibe ein JSON-{form}.",
        f"Ich brauche für {name} mit der Nummer {n} ein {form}. Bitte nur gültiges JSON.",
    )[k]
    data = {"name": name, "nr": n} if obj else [name, n]
    return text, json.dumps(data, separators=(",", ":"))


def expression(v, n, op, k):
    first = (
        f"Addiere {n} zu {v}.",
        f"Ziehe {n} von {v} ab.",
        f"Multipliziere {v} mit {n}.",
        f"Teile {v} ganzzahlig durch {n}.",
        f"Berechne {v} modulo {n}.",
        f"Lies {v} am Index {n}.",
        f"Prüfe, ob {v} größer als {n} ist.",
        f"Prüfe, ob {v} kleiner als {n} ist.",
    )
    second = (
        f"{v} plus {n}",
        f"{v} minus {n}",
        f"{v} mal {n}",
        f"Ganzzahldivision von {v} durch {n}",
        f"Rest der Division von {v} durch {n}",
        f"Element mit Index {n} aus {v}",
        f"{v} größer als {n}",
        f"{v} kleiner als {n}",
    )
    fresh = (
        f"Wie erhöhe ich {v} um {n}?",
        f"Wie verringere ich {v} um {n}?",
        f"Was ergibt das {n}-Fache von {v}?",
        f"Wie dividiere ich {v} durch {n} und runde ab?",
        f"Welcher Ausdruck liefert den Rest, wenn ich {v} durch {n} teile?",
        f"Wie greife ich in {v} auf den Eintrag mit dem Index {n} zu?",
        f"Wie teste ich, ob der Wert von {v} über {n} liegt?",
        f"Wie teste ich, ob der Wert von {v} unter {n} liegt?",
    )
    text = (
        first[op] + " Nur den Python-Ausdruck.",
        "Nur den Python-Ausdruck für " + second[op] + ".",
        fresh[op] + " Gib nur einen Ausdruck in Python zurück.",
    )[k]
    symbol = OPS[op]
    return text, f"{v}[{n}]" if symbol == "[]" else f"{v} {symbol} {n}"


def lesson(task, index, pair, style, reverse, bit, *, new=False):
    """A four-row group changes two independent parts of the request."""
    i, j = pair
    if task in ("json", "expression"):
        v = 2 * i + reverse
        if task == "json":
            return structured(NAMES[v], j, bit, style)
        return expression(VARIABLES[v], j, 2 * (style // 2) + bit, style % 2)
    a, b = (j, i) if reverse else (i, j)
    if task == "order":
        return compare(a, b, bit, style)
    if task == "python":
        return read_code(a, b, bit, style)
    if task == "identifier":
        name = VARIABLES[a] + "_" + VARIABLES[b]
        return expression(name, 1 + (5 * index + style) % 9, 2 * style + bit, (index + style) % 2)
    words = NEW if new else THINGS if task == "word" else NAMES
    if task == "word":
        return select(words[a], words[b], bit, style)
    if task == "change":
        return change(words[a], words[b], bit, style)
    if task == "evidence":
        return evidence(words[a], words[b], bit, style, 1 + (5 * index + style) % 9)
    raise ValueError(task)


def held_lesson(task, index, pair, reverse, bit, fresh, new):
    family = index % 4
    if task == "expression":
        return expression(
            VARIABLES[2 * pair[0] + reverse],
            pair[1],
            2 * family + bit,
            2 if fresh else index // 4 % 2,
        )
    if task == "identifier":
        i, j = pair[::-1] if reverse else pair
        return expression(
            VARIABLES[i] + "_" + VARIABLES[j],
            1 + (5 * index + family) % 9,
            2 * family + bit,
            2 if fresh else (index + family) % 2,
        )
    a, b = pair[::-1] if reverse else pair
    if task == "evidence":
        words = NEW if new else NAMES
        return evidence(
            words[a], words[b], bit, 4 if fresh else family, 1 + (5 * index + family) % 9
        )
    n = 8 if task == "json" else 4
    return lesson(task, index, pair, n if fresh else index % n, reverse, bit, new=new)


def cases(task, split="train"):
    if (
        task not in TASKS
        or split not in ("train", *HELD, "new")
        or (split == "new" and task not in NOVEL)
    ):
        raise ValueError("unrecognized task or split")
    training = split == "train"
    by_label = task in ("json", "expression")
    rows = bindings(not training) if by_label else pairs(not training)
    for index, pair in enumerate(rows):
        for style in range((8 if by_label else 4) if training else 1):
            for reverse, bit in product(range(2), repeat=2):
                prompt, answer = (
                    lesson(task, index, pair, style, reverse, bit)
                    if training
                    else held_lesson(
                        task, index, pair, reverse, bit, split == "phrase", split == "new"
                    )
                )
                key = f"{task}-{split}-{index}-{style}-{reverse}-{bit}"
                yield Case(key, task, prompt, answer)


@lru_cache(maxsize=1)
def training():
    rows = tuple(row for task in TASKS for row in cases(task))
    if len(rows) != 12288 or len({q.prompt for q in rows}) != 12288:
        raise ValueError("duplicate or missing practice questions")
    return rows


@lru_cache(maxsize=1)
def panel():
    rows = tuple(row for split in HELD for task in TASKS for row in cases(task, split))
    extra = tuple(row for task in NOVEL for row in cases(task, "new"))
    if (
        len(rows) != 1536
        or len(extra) != 288
        or len({r.prompt for r in rows + extra + training()}) != 14112
    ):
        raise ValueError("inconsistent held examples")
    if [q.answer for q in rows[:768]] != [q.answer for q in rows[768:]]:
        raise ValueError("unmatched tasks between phrasings")
    return rows + extra
