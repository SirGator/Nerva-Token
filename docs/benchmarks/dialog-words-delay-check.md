# Zeitrobustheit an 20 neuen Starts

**42 von 240 Namen** in der ausgewählten Bedingung, **null** in
jeder der drei Kontrollen. Die 42 Namen erfüllen alle 108 Vergleiche
pro Name einschließlich der vier ungeübten Wartezeiten.
Der Unterschied bleibt unter dem [vorab gesetzten Ziel](dialog-words-delay-check-protocol.md)
aus Commit `4fe2f1b`. Die geprüfte Kombination ist als Verfahren
zu unzuverlässig.

## Endstand nach 2.448 Updates

Jede Zeile enthält 20 Graphen mit denselben Starts 16808–16827,
Trainingsfragen und Gesamtkosten in Netzwerktakten. `spread` variiert
die Dauer zwischen erstem Namen und Fragezeichen innerhalb des Updates.
`four` verwendet immer vier Takte. `more` startet den rekurrenten
Anteil der Zellaktualisierung bei −6, `learn` bei −4. Die übrigen
Startwerte sind identisch. Die Eingabe und Ausgabe laufen über
individuelle Neuronen. Alle Antworten sind frei erzeugt.

| Plan | 0 Takte | 4 Takte | 8 Takte | Alle 0–2 | Alle 0–4 | Alle 0–8 | 12 Takte |
|---|---:|---:|---:|---:|---:|---:|---:|
| spread-more | 75 | 70 | 64 | 55 | 52 | 42 | 1 |
| spread-learn | 7 | 2 | 4 | 3 | 0 | 0 | 5 |
| four-more | 0 | 22 | 0 | 0 | 0 | 0 | 0 |
| four-learn | 0 | 2 | 0 | 0 | 0 | 0 | 0 |

Jede Zahl verlangt für einen neuen Namen alle zwölf Fragen bei
der angegebenen Dauer bzw. bei jeder genannten Dauer. Das Protokoll
verlangt mindestens 48 zusätzliche Namen über null bis acht Takte
und einen Vorteil in mindestens zwölf Starts. Gegen `spread-learn`
und gegen `four-more` erreichen wir je 42 und elf. Das primäre und das
sekundäre Kriterium sind verfehlt. Nur zwei Starts erreichen wenigstens
sechs Namen, gefordert waren 16 und insgesamt 120 Namen.
Verteilung über die Starts in aufsteigender Reihenfolge

~~~text
9 2 5 10 3 1 1 3 0 0 3 3 0 0 2 0 0 0 0 0
~~~

Bei den geübten geraden Abständen gelingen 42 Namen, darunter 14 ganze
Umkehrpaare. Bei den ungeübten ungeraden Abständen gelingen 48 und
18 Paare. Alle 42 auf den geraden Zeiten erfolgreichen Namen gelingen
auch auf den ungeraden. Keiner übersteht zusätzlich zwölf Takte.
Die drei [Entwicklungsstarts](dialog-words-delay-parameters.md)
erreichten 15/36. Die Differenz zur unabhängigen Prüfung unterstreicht
das Risiko der Auswahl an wenigen Starts.

Nach Löschen der synaptischen Kurzzeitspuren vor der Frage zählen wir
ebenfalls 42. Nach Löschen der Zellaktivität bleibt kein Name über
alle Zeiten richtig. Die [Rezeptorprobe](dialog-words-delay-persistence.md)
prüft deshalb die Zeit vor dem **ersten** Buchstaben und die Wirkung
des jeweiligen Reizes an der zugeordneten Zelle.

## Kosten und Reproduktion

Je Graph 352.512 Tokenübergänge, 117.504 stille Schritte vor der ersten
Antwort sowie 235.008 weitere Takte zwischen den Namen. 80 Graphen mit
54 Zellen und 945 Synapsen. Training 1.054,92 CPU-s, Prüfungen 13,42 CPU-s,
Einfrieren 0,76 CPU-s. 645.120 weitere freie Antworten in 109,25 CPU-s.
Höchster RSS 43.860 KiB je Prozess.

~~~sh
cd docs/benchmarks
python3 -B tools/dialog_word_delay_check.py dialog-words/delay-check.json.gz
python3 -B -m unittest discover -s tools -p 'test_dialog_word_delay_check.py'
~~~

[Programm](tools/dialog_word_delay_check.py) · [Daten](dialog-words/delay-check.json.gz)
