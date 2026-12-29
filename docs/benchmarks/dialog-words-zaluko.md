# Welche Information trägt eine Aussage über „Zaluko“?

Ein Zeichenmodell beantwortet nach zwei Definitionen 999 von 1.056
Fragen zu den beiden genannten Namen richtig. In dieser Variante fehlte
beim Training jeder Fall mit unbekannter Zuordnung. Entsprechend
gelingt keine der 528 Zurückweisungen für einen dritten Namen.
Werden auch Fragen zu nicht genannten Namen geübt, sinkt die Zahl
vollständig gelöster Gruppen mit zwei bekannten Zuordnungen.

## Was verrät eine richtige Antwort?

Im Lauf `value` erzeugt dasselbe eingefrorene Netzwerk die folgenden
Antworten. Jede Frage beginnt in einem frischen Zustand. Zwischen der
ersten Silbe und der Ausgabe läuft das Netz durchgehend.

| Eingabe | Erzeugt | Einordnung |
|---|---|---|
| Ein Zaluko ist ein Wolf. Wie viele Beine hat ein Zaluko? | `4.` | richtig |
| Ein Zaluko ist ein Rabe. Wie viele Beine hat ein Zaluko? | `2.` | richtig |
| Wie viele Beine hat ein Zaluko? | `4.` | durch die Frage allein unbestimmt |
| Wie viele Beine hat ein Wolf? | `44` | fehlerhaft |
| Wie viele Beine hat ein Rabe? | `?.` | falsche Zurückweisung |

Alle 24 Kombinationen aus einem neuen Namen und einer einzelnen
Definition gelingen in diesem Lauf. Die [Kontrolle mit einem
anderen Namen in der Frage](dialog-words-zaluko-hints.md) entlarvt
eine Abkürzung. Auf 264 solche Fragen gibt es nur 21 korrekte
Zurückweisungen. Dass die Tierart die Ausgabe ändert, belegt für sich
allein keine korrekte Bindung an den erfragten Namen.

## Zwei Definitionen und eine Frage

[Prüfplan](dialog-words-zaluko-protocol.md) mit 132 geordneten
Paaren neuer Namen. Pro Paar variieren wir für beide Namen unabhängig
Wolf und Rabe. Wir prüfen die acht Fragen nach anwesenden und die vier
Fragen nach abwesenden Namen. Jede Antwort muss einschließlich Punkt
stimmen. Die beiden Spalten `alle 8` und `alle 12` zählen Gruppen
von jeweils 132. Bei der reinen Positionsaufgabe geht es um `1.` und
`2.`, bei allen anderen Zeilen dieser Tabelle um `4.` und `2.`.

| Übung | Takte je Zeichen | Anwesend /1.056 | Alle 8 | Abwesend /528 | Alle 12 |
|---|---:|---:|---:|---:|---:|
| Position | 1 | 375 | 10 | 406 | 6 |
| Position | 2 | 180 | 2 | 389 | 0 |
| Beinzahl | 1 | 749 | 20 | 153 | 0 |
| Beinzahl | 2 | 801 | 0 | 0 | 0 |
| Nur genannte Namen | 1 | 936 | 64 | 0 | 0 |
| Nur genannte Namen | 2 | 999 | 85 | 0 | 0 |
| Zuerst Gegensätze | 1 | 773 | 1 | 167 | 0 |
| Zuerst Gegensätze | 2 | 818 | 25 | 194 | 0 |
| Position vor Beinzahl | 1 | 749 | 0 | 83 | 0 |
| Abwechselnd | 1 | 680 | 0 | 107 | 0 |
| Gemischt | 1 | 551 | 0 | 232 | 0 |
| Gemischt | 2 | 694 | 0 | 88 | 0 |
| Zusammen im Batch | 1 | 538 | 0 | 284 | 0 |
| Zusammen im Batch | 2 | 794 | 0 | 6 | 0 |

Keine gemeinsame Übung erreicht für ein Paar alle 24 Antworten
über beide Aufgaben. Die Fähigkeit zur Positionsbestimmung ist
schon für sich allein instabil. Bei zwei Takten pro Zeichen waren
es vor dem letzten Viertel 32 von 132 vollständigen Achtergruppen,
danach zwei. Aus den hier beobachteten Fehlern lässt sich keine
technische Unmöglichkeit der Rollenbindung ableiten.

## Reproduktion

[14 Lernverläufe und alle Antworten](dialog-words/zaluko.json.gz).
Ein Entwicklungsstart 16530. Jeder Graph mit 104 Neuronen und 2.220
Synapsen erhält 105.984 Folgen in 4.416 Updates, 8.690.688 Übergänge
und 211.968 Zielzeichen. 7.103,49 CPU-s Training, 666,41 CPU-s
Auswertung und 0,24 CPU-s Export. Größter gemeldeter RSS je Prozess
212.452 KiB bei bis zu zwei parallelen Läufen. Das erneut trainierte
`double` aus der Einzelkontrolle reproduziert die Prüfsummen aller
vier Graphenstände von `value`.

~~~sh
python3 -B docs/benchmarks/tools/dialog_word_zaluko.py docs/benchmarks/dialog-words/zaluko.json.gz
~~~

Die Befehle zum erneuten Training stehen im Prüfplan. Eine weitere
[Untersuchung](dialog-words-zaluko-ports.md) variiert die Zerlegung
der Namen und prüft Änderungen einzelner Silben.
