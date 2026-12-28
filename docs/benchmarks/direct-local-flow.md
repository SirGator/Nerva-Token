# Regionale Verstärkung löst das Problem beim Start nicht

Die [Vorauswahl](direct-local-flow-protocol.md) unter 64 Kombinationen
wählt genau die Referenz des [Startversuchs](direct-local-onset.md).
Alle vier Gruppen von Quellneuronen behalten den Faktor 3. Es bleibt
bei der bisherigen weichen Freisetzung und Rohaktivität als
Lernsignal, zwei Epochen mit Einzelgruppen in acht und der früheren
Schreibregel während der Ausbildung.

Damit sind der primäre Kandidat und sein Vergleich identisch. Wir
trainieren ihn pro Graph und Wörterbuch einmal. Der Gewinn gegenüber
dieser Referenz ist definitionsgemäß null. Daraus folgt keine Gleichheit
aller Profile. Die einzelnen Eingriffe auf den 20 neuen Graphen
zeigen zum Teil starke Verschiebungen der Leistung.

| Eingriff gegenüber der Wahl | Start ab Tier / 320 | Start mit Modalverb / 320 | Strom ab Tier / 10.240 | Strom mit Modalverb / 10.240 |
|---|---:|---:|---:|---:|
| Unverändert | 158 | 281 | 8.599 | 10.095 |
| Eingang 17 | 52 | 263 | 6.617 | 9.175 |
| Innere Erregung 1 | 0 | 310 | 9.422 | 10.239 |
| Innere Hemmung 17 | 5 | 265 | 7.489 | 9.870 |
| Ausgangsrückwirkung 1 | 44 | 317 | 7.909 | 10.119 |
| Lernen mit freigesetzter Aktivität | 123 | 295 | 9.431 | 10.188 |
| Steilere Freisetzung, Rohaktivität | 2 | 313 | 5.952 | 10.194 |
| Steilere Freisetzung, freigesetzte Aktivität | 3 | 304 | 9.070 | 10.202 |
| Durchgehend 24 Sätze | 2 | 251 | 9.202 | 10.070 |

Die günstigeren Trefferzahlen bei einer einzelnen Messgröße sind
explorativ. Die Ausbildung mit reduzierter innerer Erregung löst im
Strom mit vorgegebenem Modalverb fast jeden Satz und scheitert dennoch
bei jeder freien Fortsetzung ab Ruhe. Das vorab gesetzte Qualitätsziel
gilt für alle vier Bedingungen zusammen. Kein Kandidat erfüllt es.

## Kontrollen am gewählten Modell

In beiden reinen Strömen zusammen gelingen 18.694 von 20.480
Fortsetzungen, mit zufälliger Quellwahl null. Ohne die gewachsenen
erregenden Kontakte gelingen null, ohne die hemmenden 1.285.
Die lokale Wahl gewinnt gegenüber dem Mittel der vier I-Vertauschungen
7.936,25 Sätze auf allen 20 Graphen. Ohne neue schnelle Spuren im
Betrieb gelingen 18.697 Sätze. Die Kontrolle zeigt keinen positiven
Beitrag der Schreibvorgänge zu diesem Ergebnis.

## Reproduktion

[Wortfolgen, Kontakte und Prozessdaten](direct-local-flow). Die
Vorauswahl umfasst 768 Prozesse mit 2.203,407 CPU-Sekunden und
höchstens 21.548 KiB RSS je Prozess. Die Prüfung umfasst 360 Prozesse
mit 1.202,479 CPU-Sekunden und höchstens 23.380 KiB RSS je Prozess.
Im Profilnamen stehen nacheinander Gruppenplan, Eingangsverstärkung,
innere Erregung, innere Hemmung, Ausgangsrückwirkung, steilere
Freisetzung und Verwendung des freigesetzten Signals zum Lernen.

~~~sh
cargo build --locked --release --example neural_signal --features checkpoint
python3 -B docs/benchmarks/tools/direct_local_flow.py
python3 -B docs/benchmarks/tools/direct_local_flow.py --collect /tmp/new-flow --jobs 6
~~~
