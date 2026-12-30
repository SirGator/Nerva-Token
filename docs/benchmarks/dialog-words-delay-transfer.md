# Welche Zustände tragen die Reihenfolge bis zur Entscheidung?

**Nach 64 stillen Takten sind 81 von 120 Umkehrpaaren vollständig
korrekt. In 75 dieser 81 Fälle folgt die Wahl vor der Frage dem
Zustand der Eingabezellen und nach der Frage dem Zustand des Kerns.**
Dies gilt für die [breite Zeitübung mit Startwert −10](dialog-words-delay-full.md).
Es gibt in dieser Aufgabe einen messbaren Übergang von einer
positionsabhängigen Eingabespur zu einer internen Entscheidung.

## Zwei Geschichten, dieselbe Fortsetzung

Für jedes Paar werden die vier Fragen `AB?AB`, `BA?AB`, `AB?BA`
und `BA?BA` untersucht. Nur die beiden Buchstaben vor der Pause
ändern ihre Reihenfolge. Beide Äste haben denselben Takt. Der
Prüfstand übernimmt an vier Zeitpunkten jede der folgenden Gruppen
wahlweise aus dem ersten oder zweiten Ast.

- Zustände der Eingabezellen
- Zustände der inneren Zellen
- Zustände der Ausgabeneuronen
- Restzustand einschließlich der synaptischen Spuren

Das ergibt 16 Kombinationen bei gleicher, noch ausstehender Eingabe.
Anschließend läuft das unveränderte Netz bis zur Entscheidung weiter.
Die Diagnose beobachtet, welcher von elf Ports gewinnt. Die beiden
unveränderten Äste werden gegen die frei generierten Antworten
geprüft. Ein Umkehrpaar ist wertbar, wenn die vier ursprünglichen
Entscheidungen richtig sind. Alle wertbaren Paare der folgenden
Tabelle erzeugen dabei auch die vier Punkte korrekt.

Eine Gruppe gilt nur dann als entscheidend, wenn die Wahl bei
**allen 16 Kombinationen und beiden Fortsetzungen** genau der
unveränderten Antwort ihres Spenderastes folgt. Die mittleren
Spalten betreffen Eingabezellen vor und nach dem Fragezeichen und
nach dem ersten Vergleichsbuchstaben. Die nächste Spalte betrifft
den Kern nach dem zweiten Vergleichsbuchstaben. Die letzte Spalte
fordert für dasselbe Paar die Zuordnung an beiden Enden.

| Pause | Wertbar /120 | Eingang vor `?` | Eingang nach `?` | Eingang nach 1. Buchstaben | Kern nach 2. Buchstaben | Wechsel Eingang → Kern |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 103 | 103 | 101 | 99 | 102 | 102 |
| 8 | 111 | 107 | 106 | 99 | 106 | 105 |
| 22 | 98 | 93 | 95 | 91 | 93 | 91 |
| 32 | 96 | 91 | 91 | 90 | 88 | 87 |
| 64 | 81 | 80 | 78 | 73 | 75 | 75 |
| 96 | 19 | 18 | 19 | 17 | 11 | 11 |
| 128 | 2 | 1 | 1 | 0 | 1 | 0 |

## Grenzen des Befunds

Das [Positionssignal der Einzelzellen](dialog-words-finite-persistence.md)
liegt schon beim ersten Schnitt vor. Nur die beiden betroffenen
Buchstaben erhalten in den Ästen unterschiedlich getaktete Eingaben.
Die Eingangszellen haben hier keine eingehenden Synapsen. Die
Konzentration auf diese Gruppe erklärt, weshalb gerade das
[Wiederholen eines der beiden Reize](dialog-words-intervening.md)
den Vergleich empfindlich stören kann. Die übrigen Gruppen können
in früheren und späteren Zeitabschnitten weiterhin notwendig sein.
Die künstlich gemischten Zustände müssen im normalen Betrieb nicht
auftreten. Die Messung betrifft die erste Tokenentscheidung.

Bei der festen Übungsdauer 22 bestehen 78 bzw. 86 Paare in
`fixed-r10` und `fixed-r8` am geübten Zeitpunkt. Direkt vor der Frage
sind in 70 bzw. 69 Fällen die Eingabezellen ausschlaggebend.
`wide-r8` hat an keinem der sieben Zeitpunkte ein vollständig richtiges
Umkehrpaar. Seine einzelnen gelungenen Namen reichen dafür nicht aus.

## Reproduktion

80 Graphen, 6 Paare pro Graph, 7 Dauern, 4 Zeitpunkte, 2 Fortsetzungen
und 16 Kombinationen ergeben 430.080 Entscheidungen. 34,32 CPU-s,
maximal 38.460 KiB RSS je Prozess. Die Messung speichert die Sieger
aller Kombinationen. Ein externer Zugriff auf Zustände ist auf die
Diagnose beschränkt.

~~~sh
cd docs/benchmarks
python3 -B tools/dialog_word_delay_transfer.py dialog-words/delay-transfer.json.gz
python3 -B -m unittest discover -s tools -p 'test_dialog_word_delay_transfer.py'
~~~

[Programm](tools/dialog_word_delay_transfer.py) · [Entscheidungen](dialog-words/delay-transfer.json.gz)
