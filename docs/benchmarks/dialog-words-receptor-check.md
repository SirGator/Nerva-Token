# Die zusätzlichen Rückwege bestehen die unabhängige Prüfung nicht

**Mit einem Rückweg pro Eingang bestehen 77 von 240 Namen, ohne
diesen Rückweg 134.** Die Richtung aus dem
[Vorversuch](dialog-words-receptor-feedback.md) kehrt sich bei
20 neuen Starts um. Der langsame Zellzustand verbessert den
Vergleich. Dieses Ergebnis berechtigt noch zu keiner Aussage über
lange Gespräche.

## Vollständiger Vergleich

Der [Prüfplan](dialog-words-receptor-check-protocol.md) aus `f32c333`
legt 16868–16887 als Startwerte fest. Bei allen neun Kombinationen
von Vorlauf und innerer Pause muss jeder der zwölf Vergleiche eines
Namens samt Punkt stimmen. Das neutrale Zeichen und die stille
Kontrolle dauern je einen Takt. Ein Rückweg pro Eingang kostet elf
der 384 Kernkontakte. Das Gesamtbudget bleibt bei 945 Synapsen.
Die beiden Zahlen rechts erweitern die Vorlaufzeiten bis 32 Takte
bzw. zählen, wie viele Netze mindestens sechs Namen im ursprünglichen
Zeitraster beherrschen.

| Langsamer Zustand | Vorlauf | Rückweg | Vollständig /240 | Erweiterter Vorlauf /240 | Zuverlässig /20 |
|---|---|---:|---:|---:|---:|
| aus | still | 0 | 4 | 0 | 0 |
| aus | still | 1 | 5 | 0 | 0 |
| aus | Zeichen | 0 | 2 | 0 | 0 |
| aus | Zeichen | 1 | 6 | 3 | 0 |
| an | still | 0 | 103 | 1 | 10 |
| an | still | 1 | 71 | 6 | 7 |
| an | Zeichen | 0 | **134** | 15 | 12 |
| an | Zeichen | 1 | 77 | 5 | 7 |

- Im Hauptvergleich mit Zeichen und langsamem Zustand verliert das
  Netz mit Rückweg 57 Namen. Drei Starts verbessern sich, einer
  bleibt gleich. Gefordert waren 36 zusätzliche Namen und zwölf Siege.
- Bei langsamem Zustand mit Rückweg bringt das Zeichen gegenüber
  Stille sechs zusätzliche Namen in elf gewonnenen Starts. Auch das
  verfehlt das Kriterium.
- Bei Zeichen und Rückweg bringt der langsame Zustand 71 zusätzliche
  Namen und 16 Siege. Dieser Zusatzvergleich besteht.
- Sieben der geforderten 16 Netze erreichen sechs vollständige Namen
  mit allen drei Faktoren.

Wird das Zeichen erst am fertigen Netz durch gleich lange Stille
ersetzt, fallen die beiden letzten Zeilen im ursprünglichen Raster
von 134 auf null und von 77 auf eins. Die Reizgeschichte wirkt somit
auf die Entscheidung. Keine Gruppe beherrscht einen Namen, wenn
zusätzlich die inneren Pausen vier und acht verlangt werden.

## Reproduktion

160 Graphen mit 54 Neuronen und 117.504 Zielzeichen je Training.
1.841,49 CPU-s Training, 28,24 CPU-s Zwischenprüfungen, 1,51 CPU-s
Einfrieren, 191,80 CPU-s für das Zeitraster und bis zu 76.504 KiB
RSS pro Prozess.

~~~sh
cd docs/benchmarks
python3 -B tools/dialog_word_receptor_check.py dialog-words/receptor-check.json.gz
~~~

[Programm](tools/dialog_word_receptor_check.py) · [Antworten und Aufwand](dialog-words/receptor-check.json.gz)
