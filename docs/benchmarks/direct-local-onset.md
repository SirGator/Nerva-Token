# Die erste Antwort und die nächste Antwort verlangen unterschiedliche Übung

**315 von 320 Starts** ab Tiername gelingen nach Ausbildung mit
Einzelsätzen. Dieselben Graphen erzeugen in ununterbrochenen Sitzungen
ab Tiername nur **40 von 10.240** vollständigen Sätzen. Training über
24 Sätze kehrt das Muster weitgehend um. Die Erholung durch regelmäßig
vorgegebene Modalverben hatte in der [gemischten Prüfung](direct-local-stories.md)
einen Teil der Schwäche verdeckt.

## Gleiche Modelle, vier getrennte Aufgaben

[Vorab festgelegter Versuch](direct-local-onset-protocol.md). Bei
vorgegebenem Modalverb ist immer die beim Lernen ausgeschlossene
Kombination aus Tier und Modalverb gefragt. Die freie Fortsetzung
beginnt nur mit dem Tier und verlangt ein Modalverb, das richtige
Tierverb und den Punkt. Auch das vorherige Satzende fließt im Strom
als tatsächlich erzeugtes Wort zurück. Jeder Messblock beginnt neu.

| Gruppen beim Lernen | Start ab Tier / 320 | Start mit Modalverb / 320 | Strom ab Tier / 10.240 | Strom mit Modalverb / 10.240 | Gemischt / 10.240 |
|---|---:|---:|---:|---:|---:|
| Einzelsätze | 315 | 320 | 40 | 1.252 | 627 |
| 24 Sätze, signed | 15 | 220 | 8.582 | 9.963 | 9.365 |
| 24 Sätze, frühere Schreibregel | 11 | 223 | 9.359 | 10.101 | 9.967 |
| Ausgewählte Mischung | 144 | 252 | 8.297 | 10.145 | 9.347 |

Die Auswahl auf sechs getrennten Grundgraphen mit ausschließlich
geübten Paaren unter 20 Varianten bevorzugt die frühere Schreibregel
beim Lernen. Zwei Epochen mit Einzelgruppen und sechs mit
24er-Gruppen wechseln mit rotierender Lage im Achterzyklus.
Im Betrieb verwenden alle Varianten dasselbe Profil signed.

Die Mischung gewinnt auf den 20 Prüfgraphen 133 erste Antworten
gegenüber den entsprechenden 24er-Gruppen, auf 15 Graphen mehr als
null. Der Rückgang um 10,37 Prozentpunkte im freien Strom überschreitet
die Toleranz von zwei Punkten. Die früheren Schreibparameter im
24er-Training gewinnen gegenüber signed in der gemischten Sitzung
602 Antworten, aber nur auf zwölf Grundgraphen. Auch diese Bestätigung
scheitert am Kriterium. Keines der Verfahren erreicht 95 % in allen
vier getrennten Maßen.

## Fehler und Eingriffe

Beim freien Strom nach Einzeltraining entstehen 10.196 frühe Punkte
direkt nach dem Tier. In der Mischung sind es noch 658. Insgesamt
betreffen 1.910 der 1.943 Fehler das Modalverb. Nur 26 betreffen
das Tierverb nach einem gültigen Modalverb und sieben das Satzende.

| Eingriff an der Mischung | Beide getrennten Ströme / 20.480 |
|---|---:|
| Lokale Wahl | 18.442 |
| Quellen zufällig bei gleicher Zeit, Vorzeichen und Ziel | 0 |
| Neu entstandene E blockiert | 61 |
| Neu entstandene I blockiert | 1.542 |
| Hemmende Quellen vertauscht, Mittel aus vier Läufen | 10.416,75 |
| Keine neuen Kurzzeitspuren im Betrieb | 18.455 |

Die richtige Zuordnung der hemmenden Quellen gewinnt auf allen
20 Grundgraphen. Es gab einen Gleichstand in der I-Blockade über alle
fünf Aufgaben. Bei einem Gleichstand endet nur der jeweilige Versuch.
Der unveränderte Kandidat zeigt keinen messbaren Vorteil durch
zusätzliche Schreibvorgänge im Betrieb.

## Reproduktion

[Protokollierte Wortereignisse, Kontakte und Prozessdaten](direct-local-onset).
240 Auswahlprozesse mit 676,890 CPU-Sekunden und maximal 20.896 KiB RSS
sowie 160 Prüfprozesse mit 630,806 CPU-Sekunden und maximal 22.076 KiB
RSS je Prozess. Der Prüfer vergleicht auch die erste Antwort in jeder
Sitzung mit dem entsprechenden Einzelversuch aus Ruhe.

~~~sh
cargo build --locked --release --example neural_signal --features checkpoint
python3 -B docs/benchmarks/tools/direct_local_onset.py
python3 -B docs/benchmarks/tools/direct_local_onset.py --collect /tmp/new-onset --jobs 6
~~~
