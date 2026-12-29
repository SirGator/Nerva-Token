# Warum bleibt nach einem Absatz die Antwort aus?

Nach den ersten beiden [Leseversuchen](german-reading-protocol.md)
untersuchen wir die gleichen eingefrorenen Netze noch einmal mit
kleinen, vertrauten Aufgaben. Je 160 identische Fragen aus dem
[Entwicklungsdatensatz](dialog-practice.md) folgen auf verschiedene
Vorgeschichten. Alle Aufgaben sind ohne den Vorspann lösbar. Die
Kombinationen der bekannten Elemente kamen im Training nicht vor.
Es sind 32 Positions-, 48 Wort-, 48 Ausdrucks- und 32 Eintragsfragen,
innerhalb der Gruppen per Hash der Frage ausgewählt. Die korrekte
Fortsetzung muss einschließlich Endsignal in 32 Tokens gelingen.

| Länge des Vorspanns in Tokens | Wiederholung, Basis | Fließtext, Basis | Wiederholung, Zellregel | Fließtext, Zellregel |
|---:|---:|---:|---:|---:|
| 0 | 73 | 73 | 131 | 131 |
| 1 | 71 | 71 | 131 | 131 |
| 16 | 64 | 62 | 100 | 29 |
| 64 | 59 | 58 | 46 | 25 |
| 256 | 4 | 1 | 0 | 0 |
| 1.024 | 0 | 0 | 0 | 0 |

Der [Test](tools/dialog_history.py) nimmt jeweils die letzten Tokens
eines wiederholten Eintrags über eine Person oder eines eigens
geschriebenen Absatzes über eine Straßenbahn. Der Anfang kann mitten
in ein Wort fallen. Die beiden Vorspänne enden mit demselben
Zeilenumbruch. Bei Länge eins sind sämtliche Antworten für beide
Vorspänne identisch. Bei 256 Tokens mit [Zellregel](dialog-gate.md)
folgt in **allen 320 Fällen sofort das Endsignal**.

## Eingriffe bei 256 Tokens

| Eingriff nur vor der Frage | Wiederholung, Basis | Fließtext, Basis | Wiederholung, Zellregel | Fließtext, Zellregel |
|---|---:|---:|---:|---:|
| Keiner | 4 | 1 | 0 | 0 |
| Schreiben im Vorspann blockiert | 47 | 21 | 102 | 8 |
| Am Ende des Vorspanns Spuren gelöscht | 50 | 19 | 71 | 2 |
| Nur Spuren erhalten | 1 | 4 | 20 | 57 |
| Alles zurückgesetzt | 73 | 73 | 131 | 131 |
| Gleich lange Zeit ohne Eingabe | 41 | 41 | 131 | 131 |

Die letzte Zeile ist eine einzige Kontrolle je Netz mit 768 Takten.
Bei der Zellregel bleiben nach Stille zwar 131 Antworten richtig,
doch fünf zuvor richtige Antworten gehen verloren und fünf andere
gelingen neu. Der vollständige Neustart reproduziert sämtliche
Tokenfolgen. Er dient nur als Kontrolle. Bei „Nur Spuren erhalten“
werden Zellaktivität und die lokale Vorgeschichte der
Schreibdetektoren gelöscht. Im weiteren Verlauf der Frage ist die
normale Plastizität in allen Bedingungen wirksam.

Während wiederholter Einträge verändert das Schreiben auch die
nachfolgende Aktivität. Das Blockieren von Schreibvorgängen während
des Vorspanns kann daher einen anderen Effekt haben als das spätere
Löschen der Spuren. Beim Fließtext und der Zellregel helfen beide
Eingriffe wenig. Dort bleiben nach dem Zurücksetzen der Zellaktivität
und der Detektoren immerhin 57 Aufgaben lösbar. Diese Unterschiede
motivieren ein Training mit wechselnder Vorgeschichte. Ein einzelner
Seed, zwei wiederholte Texte und eine feste Fragenmenge erlauben
keine allgemeine Aussage über Längen oder verlässliches Lesen.

## Reproduktion

Der [Diagnosemodus](../../examples/neural_dialog/history.rs) erzeugt
pro Bedingung einen befristeten Zustandspunkt vor der ersten Frage.
Er dient dazu, den gleichen Versuch mit verschiedenen Fragen vom
gleichen Ausgangspunkt zu wiederholen. Die Generierung erhält weder
diesen Punkt als zusätzliche Eingabe noch frühere Tokenlisten.
CPU und CUDA prüfen das verzweigungsfreie Ergebnis für dieselbe
Eingabe und die Wiederholbarkeit der Zweige. Die beiden Messungen
liefen auf der CPU. Die [Basis](dialog-history/base.json.gz)
benötigte 89,26 s und maximal 67.132 KiB RSS, die
[Zellregel](dialog-history/mixed.json.gz) 72,83 s und 67.448 KiB.
Andere Messungen liefen gleichzeitig.

~~~sh
cargo build --release --locked --features cuda,checkpoint --example neural_dialog
python3 -B docs/benchmarks/tools/dialog_history.py /tmp/new.json.gz --model "$MIXED"
python3 -B docs/benchmarks/tools/dialog_history.py docs/benchmarks/dialog-history/mixed.json.gz
python3 -B docs/benchmarks/tools/dialog_history.py docs/benchmarks/dialog-history/base.json.gz
~~~

Die [Kurzaufgaben mit fortlaufender Eingabe](direct-local-continuity.md)
zeigten in einem anderen Lernverfahren ebenfalls einen Einbruch nach
früheren Reizen. Die Zahlen beziehen sich hier auf zwei trainierte
Dialoggraphen mit 770 direkten Ausgaben.
