# Erst ähnliche Namen üben, dann alle Kombinationen

**837 von 864 Verläufen mit 32 Fragen bleiben im Pilot fehlerfrei.**
Das Ergebnis gilt für den Vergleich kurzer Namen, etwa `AB?BA`.
Das Netz hat 18 Namen kennengelernt und wird mit zwölf neuen
Kombinationen derselben Zeichen geprüft. Die drei Starts dienten zur
Auswahl unter 24 Bedingungen. Der [Prüfplan](dialog-words-stream-practice-check-protocol.md)
legt die Messung an 20 neuen Starts fest.

## Welche Aufgaben lernt das Netz in welcher Reihenfolge?

Jede Hälfte enthält 1.224 Updates zu je 24 Fragen. Die Hälfte der
Fragen vergleicht identische Namen. Die Varianten unterscheiden sich
darin, wie die anderen zwölf Aufgaben gewählt werden. Eine Verwechslung
von Anfang und Ende wird mit `AB?BA` geprüft, eine einzelne Änderung
mit `AB?AC` oder `AB?CB`. Für einen gleichen Vergleich soll `1.` und
sonst `2.` erscheinen. Antworten und Satzzeichen entstehen in den
Ausgabeneuronen.

Die Tabelle zählt vollständig gelöste [32er-Folgen](dialog-words-streams.md)
von je 864. Die Spalten geben die Zahl der [zusammenhängenden
Übungsfragen](dialog-words-stream-length.md) an. Die ersten vier
Varianten beginnen mit reiner Vertauschung. „Ähnlich“ enthält die
Hälfte Vertauschungen und je ein Viertel gleiche erste oder gleiche
letzte Zeichen unter den ungleichen Vergleichen.

| Übungsfolge | Fest 2 | Fest 8 | Entwicklung 2 | Entwicklung 8 |
|---|---:|---:|---:|---:|
| Tausch, dann ähnlich (`near`) | 238 | 370 | 288 | 424 |
| Tausch, dann alle 17 Alternativen gleich oft (`span`) | 277 | 375 | 327 | 370 |
| Tausch, dann vier gleich häufige Gruppen (`equal`) | 317 | 426 | 379 | 380 |
| Tausch, dann zusätzlich Zeichen an anderer Stelle (`linked`) | 303 | 503 | 405 | 512 |
| Ähnlich, dann alle 17 Alternativen gleich oft (`switch`) | 569 | 723 | 614 | **837** |
| Beide Hälften mit vier gleich häufigen Gruppen (`flat`) | 10 | 43 | 265 | 309 |

Die vier Gruppen sind Tausch, gleiche erste Stelle, gleiche letzte
Stelle und alle übrigen Vergleiche. `linked` verwendet nur solche
übrigen Namen, bei denen ein Zeichen an der anderen Stelle vorkommt.
Die ersten fünf Zeilen verändern sowohl die Häufigkeiten als auch
die zeitliche Abfolge der Aufgaben. Ob die Reihenfolge allein
entscheidend ist, prüft die unabhängige Messung mit gemischten Batches.

## Was bedeutet die beste Summe?

Die 837 vollständigen Verläufe verteilen sich auf **287, 262 und 288**
je Start. 27.620 von 27.648 Entscheidungen sind richtig. Die 28 Fehler
liegen auf 27 Verläufen, auf keinen der 27 Fehler vor der letzten
Position folgt direkt ein weiterer Fehler. Nach allen 24 festgelegten
Vorgeschichten des Tests über zwei Fragen bestehen 26 von 36 Namen.
Hier muss jeder Name alle zwölf Vergleiche frisch und nach jeder
Vorgeschichte bestehen. Bei fester Struktur sind es 25 von 36.

Das Schließen einer Frage und Neubeginnen der nächsten ist eine
wichtige Teilfähigkeit. Ob sich eine frühe Angabe gezielt über viele
Folgefragen nutzen lässt, bleibt gesondert zu prüfen.

## Kosten

72 Graphen aus den Starts 16530–16532. 2.448 Updates, 117.504
Zielzeichen und 381.888 oder 403.920 Übergänge je Graph.
Zwei Takte pro Zeichen und einer vor der Antwort, initialer rekurrenter
Gate-Koeffizient −1. Die feste Topologie bleibt bei 54 Neuronen und
945 Synapsen. Mit Oja und Strukturentwicklung werden 31 Zellen und
377–411 zusätzliche Verbindungen neben den 62 Relaiskanten gebildet,
92–93 Kontakte entfernt. Endstand 85 Neuronen, 1.292–1.326 Synapsen.
Ein kausaler Effekt einer einzelnen Wachstumsregel lässt sich aus
diesem Paket nicht ableiten.

Training 1.237,32 CPU-s, Einzelmessungen und Einfrieren 17,92 CPU-s,
zwei Runden 61,69 CPU-s, lange Folgen 97,48 CPU-s. Maximal 50.904 KiB
RSS pro Prozess. Die zwölf `near`-Kontrollen stimmen mit dem früheren
Längenversuch bis zu Prüfsummen und allen freien Ausgaben überein.

~~~sh
cd docs/benchmarks
python3 -B tools/dialog_word_stream_practice.py dialog-words/stream-practice.json.gz
python3 -B -m unittest discover -s tools -p 'test_dialog_word_stream_practice.py'
~~~

[Programm](tools/dialog_word_stream_practice.py) · [Verläufe](dialog-words/stream-practice.json.gz)
