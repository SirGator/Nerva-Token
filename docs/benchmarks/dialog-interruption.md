# Welche Angabe bleibt nach einem Zwischensatz wirksam?

[Störtext vor der Frage](dialog-history.md) prüft, ob ein Netz
irrelevante Vorgeschichten verarbeiten kann. Bei zwei der drei folgenden Aufgaben steht der benötigte
Hinweis vor der Unterbrechung.
Jeder Lauf enthält 16 Fragenpaare pro Länge und Aufgabe. Die beiden
Fragen eines Paars unterscheiden sich in genau einer Zahl oder einem
Namen. Wir zählen nur Paare, bei denen beide vollständigen Antworten
einschließlich Stoppsignal richtig sind.

* **Nummer** fragt nach der früher zugeordneten Ziffer. Beide Fragen
  betreffen dieselbe Person.
* **Früher** fragt nach dem ersten von zwei Namen. Der zweite Name
  ist innerhalb des Paars gleich.
* **Jetzt** fragt nach dem zweiten Namen. Dieser folgt erst nach der
  Unterbrechung. Hier ist der erste Name im Paar gleich.

Ohne Unterbrechung ist jeweils eine der beiden Aufgaben eine
ausgesparte Kombination der [Übungsaufgaben](dialog-practice.md).
Die andere wurde trainiert. Für die verlängerten Aufgaben stehen
ein bis acht eigenständig formulierte Sätze zwischen Eintrag und
Frage oder zwischen den beiden Namen. Keiner dieser vollständigen
Texte kommt im Übungstraining vor. Die geänderte Syntax, der Inhalt
der Sätze und die zeitliche Entfernung wirken hier gemeinsam.

## Aus Ruhe, Seed 16452

| Zwischensätze | Zusätzliche Tokens im Median | Basis Nummer / Früher / Jetzt | Zellregel Nummer / Früher / Jetzt |
|---:|---:|---:|---:|
| 0 | 0 | 0 / 0 / 2 | 16 / 3 / 14 |
| 1 | 10 | 0 / 0 / 2 | 0 / 0 / 16 |
| 2 | 32 | 0 / 0 / 2 | 0 / 0 / 0 |
| 4 | 66 | 0 / 0 / 4 | 0 / 0 / 0 |
| 8 | 139 | 0 / 0 / 0 | 0 / 0 / 0 |

„Die Sonne scheint.“ genügt als Unterbrechung, damit die
Nummernaufgabe mit Zellregel von 16 auf 0 vollständige Paare fällt.
Acht der 32 einzelnen Nummern sind noch richtig. Die Kontrolle
„Jetzt“ gelingt nach diesem Satz bei allen 16 Paaren und scheitert
ab dem zweiten Zwischensatz ebenfalls. Dieser letzte Einbruch lässt
sich allein mit einer zu großen Entfernung zwischen gesuchtem Wort
und Antwort nicht erklären. Diese kurze Reihe untersucht einen festen
Satzverlauf und ein Modell pro Einstellung.

Die [Basis](dialog-interruption/base.json.gz) benötigte auf der CPU
36,93 s und maximal 66.920 KiB RSS, der [Graph mit Zellregel](dialog-interruption/mixed.json.gz)
36,75 s und 67.248 KiB. Je 480 freie Antworten, höchstens 16 Tokens.
Die [Messung](tools/dialog_interruption.py) enthält keine
Antwortvorgabe für das Modell.

~~~sh
python3 -B docs/benchmarks/tools/dialog_interruption.py /tmp/trial.json.gz --model "$MIXED"
python3 -B docs/benchmarks/tools/dialog_interruption.py docs/benchmarks/dialog-interruption/mixed.json.gz
~~~
