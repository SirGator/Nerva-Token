# Welche Rolle spielt die erste Klammer bei JSON?

**Im Netz mit zwei zusätzlichen Takten wirkt die erste Klammer auf
die dritte Entscheidung in allen 96 vertraut formulierten Fragen.**
In 57 Fällen passen beide untersuchten Fortsetzungen zu der jeweils
vorgegebenen Klammer. Im ursprünglichen Graphen gelingt das fünfmal.
Den größten Anteil der verbleibenden Fehler verursachen die Namen.

## Was die Graphen selbst ausgeben

Die Beispiele verlangen entweder `["Lina",1]` oder
`{"name":"Lina","nr":1}`. Für die Struktur muss die Ausgabe selbst
enden und genau die verlangte Form mit einem Text und einer ganzen
Zahl haben. Bei Objekten müssen die beiden Schlüssel stimmen.
Die Spalten für Namen und Zahlen zählen nur strukturell passende
Antworten. Antworten mit falschem Namen können eine richtige Zahl
enthalten und umgekehrt. Je Zeile gibt es 48 Aufgaben.

| Plan | Form | Selbst beendet | Passende Struktur | Name richtig | Zahl richtig | Vollständig |
|---|---|---:|---:|---:|---:|---:|
| `all` | Array | 48 | 17 | 17 | 16 | 16 |
| `all` | Objekt | 34 | 4 | 4 | 4 | 4 |
| `feedback1` | Array | 48 | 36 | 26 | 36 | 26 |
| `feedback1` | Objekt | 13 | 10 | 5 | 10 | 5 |
| `feedback2` | Array | 48 | 48 | 38 | 46 | 36 |
| `feedback2` | Objekt | 48 | 37 | 21 | 35 | 19 |
| `prepare3` | Array | 47 | 2 | 2 | 2 | 2 |
| `prepare3` | Objekt | 1 | 0 | 0 | 0 | 0 |

Die [Trainingspläne](dialog-assistant-timing.md) unterscheiden sich
durch die Zeit vor der ersten oder zwischen weiteren Entscheidungen.
Bei `feedback2` haben die 41 misslungenen Antworten ihren ersten
Fehler in 37 Fällen beim Namen und in vier Fällen bei der Zahl.
Bei den 48 Objekten wählt dieser Graph bis zum Personennamen alle
vorgegebenen Teile richtig. Am Namen selbst scheitert er 27-mal.

## Gleiche Frage, andere erste Klammer

Für dieselbe Frage geben wir `["` und `{"` vor und beobachten,
welche Zelle am dritten Schritt gewinnt. Im ersten Fall müsste der
Personenname beginnen, im zweiten das Wort `name`. Beide Anfangsfolgen
haben zwei Tokens. Nur die erste Klammer wechselt. Zu jedem der 48
Inhalte gehören zwei Aufgaben. Jede davon erhält beide Anfänge.
Diese Diagnose ist vom freien Generieren getrennt.

| Plan | Gewinner wechselt /96 | Beide Fortsetzungen passend /96 | Personenname nach richtigem Anfang /96 | Zahl nach richtigem Anfang /96 |
|---|---:|---:|---:|---:|
| `all` | 67 | 5 | 28 | 93 |
| `feedback1` | 95 | 35 | 38 | 95 |
| `feedback2` | 96 | 57 | 59 | 92 |
| `prepare3` | 53 | 0 | 2 | 90 |

Ein veränderter Gewinner allein ist kein Erfolg. Beispielsweise
reagiert `prepare3` in 53 Fällen, ohne einmal beide Alternativen
korrekt fortzusetzen. Bei den letzten beiden Spalten geben wir bis
zur jeweiligen Stelle die richtige Antwort vor. Die Tatsache, dass
die Zahlen oft gelingen, obwohl sie später folgen, spricht gegen
eine Erklärung allein durch den zeitlichen Abstand.

## Umformulierte Aufgaben

In allen vier Netzen beginnt keine der 96 Umformulierungen mit der
geforderten Klammer. Mit zwei zusätzlichen Takten reagiert die dritte
Wahl bei 79 Fragen auf die erzwungene Klammer. Beide Alternativen
passen in keinem Fall. Das Netz mit einem zusätzlichen Takt kommt
hier auf neun. Der [Positionsvergleich](dialog-assistant-json-position-protocol.md)
trennt den Wortlaut von der Stellung des Satzes zum Ausgabeformat.

## Reproduktion

Die [Frage und Auswertung](dialog-assistant-json-signal-protocol.md)
wurden nach Kenntnis der ersten freien Treffer und vor der
Verzweigung festgelegt. Für die 1.536 Verläufe auf vier eingefrorenen
Netzen wurden insgesamt 23,60 Sekunden Laufzeit und 23,10 CPU-Sekunden
gemessen. Der größte Prozess erreichte 308.224 KiB. Der Versuch
verwendet denselben Startwert für alle vier Pläne.

~~~sh
python3 -B docs/benchmarks/tools/dialog_assistant_json_signal.py \
    docs/benchmarks/dialog-assistant
~~~

Die [Prüfung](tools/dialog_assistant_json_signal.py) vergleicht die
Zielzeichen und die Position der Inhalte und verlangt vom Verlauf
mit korrektem Anfang dieselben Entscheidungen wie bei der freien
Ausgabe bis einschließlich des ersten Fehlers. Für eine neue
Aufnahme mit denselben Exporten und demselben Programm zusätzlich
`--root LAUFORDNER --binary PROGRAMM` angeben.
