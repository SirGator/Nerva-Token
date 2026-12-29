# Die Kombination von Vorgeschichte und letztem Reiz verbessert die Vorhersage

Wenn nur die Summe der beiden Einflüsse erhalten bleibt, steigt
der Verlust des direkten Sprachmodells mit positiver Übertragung
um **0,04999 Nats pro Ziel**. In der bisherigen Fassung mit denselben
gewählten Kontaktpartnern bleibt er fast gleich. Der Unterschied
beträgt 0,05003 Nats, liegt auf allen acht Graphen und allen drei
Validierungsbüchern in derselben Richtung und übertrifft die
[festgesetzten 0,02 Nats](direct-local-interaction-protocol.md).

## Welcher Teil der Ausgabe hängt von beiden Eingaben ab?

In jeder Gruppe von acht Textabschnitten kombinieren wir jeden
Anfang mit jedem der acht letzten Tokens vor dem Ziel. Für jedes
Ausgabeneuron betrachten wir den um den Mittelwert über die
Ausgänge bereinigten Wert. Die [additive Projektion](direct-interaction-protocol.md)
behält die Zeilen- und Spaltenmittel bei. Nur die ursprünglichen
Kombinationen erhalten eine Bewertung für ihre Textvorhersage.

S verwendet die bisherige vorzeichenbehaftete Übertragung.
P hat dieselben Anfangskontakte und verwendet im gemeinsamen
Training und bei der Auswertung die [positive Übertragung](direct-local-cutoff.md).
Bei F gilt diese bereits für die [lokale Wahl der Partner](direct-local-positive.md).
Die zusätzliche Bedingung ohne Schreiben sperrt die Änderung
der kurzzeitigen synaptischen Übertragungsstärken im Test.

| Modell | NLL | Additive NLL | Treffer vor / nach | Andere Gewinner | Gemeinsamer Anteil der Variation |
|---|---:|---:|---:|---:|---:|
| S | 3,240330 | 3,240292 | 3.314 / 3.305 | 148 | 0,0050 % |
| S ohne Schreiben | 3,240191 | 3,240231 | 3.313 / 3.304 | 147 | 0,0047 % |
| P | 3,207619 | 3,257609 | 3.510 / 3.276 | 3.560 | 1,1409 % |
| P ohne Schreiben | 3,207365 | 3,257372 | 3.500 / 3.278 | 3.550 | 1,1371 % |
| F | 3,207495 | 3,257488 | 3.513 / 3.275 | 3.550 | 1,1462 % |
| F ohne Schreiben | 3,207258 | 3,257285 | 3.506 / 3.279 | 3.555 | 1,1423 % |
| F nur E lokal | 3,206561 | 3,255319 | 3.525 / 3.294 | 3.406 | 1,0917 % |
| F nur I lokal | 3,242042 | 3,280008 | 3.503 / 3.271 | 3.280 | 0,9262 % |
| F beide zufällig | 3,241831 | 3,279870 | 3.453 / 3.260 | 3.374 | 0,8885 % |

Die acht Wiederholungen umfassen zusammen 18.432 Entscheidungen
pro Zeile auf denselben 2.304 Textstellen. Sie sind keine 18.432
unabhängigen Teststellen. P verbessert die ursprüngliche NLL
gegenüber S um 0,03271. Der Gewinn durch die Wechselwirkung
ist noch höher, weil sich der additive Anteil zugleich verschlechtert.
Der Trigrammvergleich auf [denselben Textstellen](direct-interaction.md)
erreicht weiterhin 2,88265 Nats mit 0,26718 Nats Beitrag der
Wechselwirkung.

Bei F erhöht die lokale E-Wahl den Beitrag der Wechselwirkung
im Mittel um 0,01137 Nats, die I-Wahl um 0,00058 und ihre
Wechselwirkung um 0,00131. Der E-Beitrag ist auf allen acht
Graphen positiv. Auch bei zufälligen Quellen verbessert die
Verknüpfung die NLL um 0,03804. Der Schwelleneingriff umfasst
den gesamten gemeinsamen Lernverlauf. Er lokalisiert die Wirkung
deshalb nicht auf eine bestimmte Zellgruppe oder Synapse.

## Offene Frage zur Zeitspanne

Bei P bleiben nach Abschalten des Schreibens 0,05001 Nats
Beitrag übrig. Das genügt als Hinweis auf die Nutzung anderer
Zustände. Die Vorgeschichte enthält auch den direkt vorletzten
Reiz. Den Einfluss älterer Reize prüft der
[geplante Tausch von Zustandsanteilen](direct-local-history-protocol.md)
mit identischen letzten Tokens.

## Reproduktion

~~~sh
python3 -B docs/benchmarks/tools/direct_local_interaction.py
python3 -B docs/benchmarks/tools/direct_local_interaction.py --export-dir NEU --models MESSUNGEN --books BUECHER --jobs 6
~~~

Die [Messungen](direct-local-interaction/) verwenden die Prüfsummen
der gespeicherten Graphen aus den drei vorangegangenen Versuchen.
Für den Neulauf liegen ihre Ordner unter MESSUNGEN. Die 72 CPU-Prozesse
benötigten summiert 3.618,66 s Laufzeit bei höchstens 50.576 KiB
RSS pro Prozess.
