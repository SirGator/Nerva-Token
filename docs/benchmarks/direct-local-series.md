# Fortlaufende Folgen über 1.024 Tokens

Die [gute Paarleistung](direct-local-stability.md) bricht im langen
durchgehenden Versuch ein. Die 40 Modelle lösen nur **1.812 von 10.240**
Aufgaben. Werden die kurzfristigen Spuren nach jedem Tick diagnostisch
gelöscht, sind es **10.240 von 10.240**. Die neuronale Aktivität läuft
in beiden Fällen ununterbrochen. Die Architektur soll weiterhin aktive
Kurzzeitspuren verwenden. Das Löschen dient der Ursachenprüfung.

## Langzeitverlauf

[Protokoll](direct-local-series-protocol.md) auf 15888 bis 15907.
Ein Umlauf enthält die vier Aufgaben in einer Folge mit allen 16
benachbarten Übergängen. Jedes Modell bearbeitet 16 Umläufe ohne
Neustart. Jede Farbe und Anweisung kommt von außen. Alle gewählten
Fortsetzungen und Satzzeichen fließen in die folgenden Entscheidungen
ein. Die 1.024 Tokens umfassen 512 externe und 512 erzeugte Tokens.
In keiner Bedingung gab es einen Gleichstand.

| Eingriff | Ganze Folgen / 10.240 | Erstes Viertel / 2.560 | Letztes Viertel / 2.560 |
|---|---:|---:|---:|
| Unverändert | 1.812 | 1.235 | 165 |
| Spuren nach jedem Tick gelöscht | 10.240 | 2.560 | 2.560 |
| Zufällige Quellwahl | 2.346 | 714 | 542 |
| Neue E gesperrt | 1.010 | 255 | 207 |
| Neue I gesperrt | 2.116 | 1.233 | 234 |
| Alte innere E gesperrt | 2.906 | 1.197 | 547 |
| Alte innere I gesperrt | 436 | 436 | 0 |
| Rückwirkung der Ausgänge gesperrt | 2.105 | 1.299 | 255 |
| Grundströme gelöscht | 1.553 | 1.055 | 149 |

Kein Graph löst beide Zuordnungen vollständig ohne Eingriff.
Die vier I-Vertauschungen ergeben 1.739, 1.544, 1.698 und 1.445
richtige Aufgaben. Die unveränderte Belegung gewinnt im Mittel 0,02043
bei der Wahrscheinlichkeit der richtigen Antwort und des Punktes mit
14 gewonnenen Graphen. Der geforderte Abstand von 0,03 wird verfehlt.
Auch die zufällige Quellwahl wird im langen Versuch nicht übertroffen.

## Pause zwischen Farbe und Anweisung

| Ticks ohne Reiz | Normal / 10.240 | Spuren gelöscht / 10.240 |
|---:|---:|---:|
| 0 | 1.812 | 10.240 |
| 1 | 2.684 | 8.896 |
| 2 | 3.197 | 5.888 |
| 4 | 3.680 | 5.120 |
| 8 | 3.856 | 5.120 |
| 16 | 3.720 | 5.120 |

Selbst beim Löschen sinkt der Erfolg ab vier zusätzlichen Ticks auf
50 %. Die Fähigkeit zur laufenden Verarbeitung und die Wirkdauer
eines Hinweises sind getrennte Probleme. Keine Verzögerung zeigt den
vorgegebenen Vorteil durch Schreiben. Das Training sah ausschließlich
Einzelsätze ohne Pausen. Alle Urteile betreffen dieses Training und
die hier verwendete Schreibregel.

## Reproduktion

[Ausgabewerte und Ressourcen](direct-local-series), 40 Prozesse,
417,70 CPU-Sekunden, höchstens 32.204 KiB RSS je Prozess.
Die Spalte conditional liefert die Punktwahrscheinlichkeit auf einer
kurzen separaten Verzweigung nach korrekter Farbe, falls die echte
Entscheidung falsch war. Sie enthält in diesem Fall alle fünf Logits.
Die freie Folge wird von der Verzweigung nicht korrigiert.

~~~sh
cargo build --release --locked --example neural_signal --features checkpoint
python3 -B docs/benchmarks/tools/direct_local_series.py
python3 -B docs/benchmarks/tools/direct_local_series.py --collect /tmp/new-local-series

# Einen der Einzelgraphen mit Wortliste speichern und ansprechen
bin=target/release/examples/neural_signal
"$bin" --local-pairing switch series save 15888 0 /tmp/choice-15888.nvt
"$bin" --complete /tmp/choice-15888.nvt 'weiß gleich weiß. schwarz anders' 2
~~~
