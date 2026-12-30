# Übt ein gemeinsamer Dialoggraph den Unterschied zwischen zwei Aufträgen?

Beim [ersten Graphen](dialog-assistant-signal.md) steht das
richtige Wort bei 19 von 48 Aufgabenpaaren in beiden Richtungen vor
dem jeweils anderen Kandidaten. Bei vielen übrigen Fällen ändert die
Frage bereits die Präferenz. Wir prüfen, wie weit ein gemeinsamer
Lernschritt mit passenden Gegenbeispielen diese Schwäche verringert.

## Vor dem ersten Trainingslauf

Wir verwenden die ursprünglichen 12.544 Übungsfragen, den direkten
Graphen `all` mit Startwert 17034 und dieselben 24 Epochen. Die
frühere [Referenz](dialog-assistant-practice-protocol.md) erhält
unverändert die normale Längensortierung des Trainers. Drei weitere
Läufe verwenden genau dieselbe neue Reihenfolge. Die 3.072
synthetischen Vierergruppen bleiben zusammen. Je zwei aufeinanderfolgende
Fälle einer Gruppe unterscheiden sich in der entscheidenden Anweisung.
Die 256 natürlichen Fragen werden nach Länge sortiert und paarweise
zusammengefasst. Zwischen solchen Fragen besteht keine konstruierte
Bedeutungsbeziehung. Ihre Zusatzvergleiche werden separat gezählt.

Pro Epoche sortieren wir Vierergruppen nach Länge der längsten Folge,
lösen Gleichstände anhand des festgelegten Startwertes und der Epoche,
bilden Pakete aus 16 Gruppen und mischen die 196 Pakete. Jede Frage
kommt genau einmal vor. Beim Training und bei der freien Generierung
beginnt jede Frage aus Ruhe. Die Aufnahme der Fragereize, die
Rückkopplung der Antwort und alle drei Lernphasen bleiben unverändert.

| Plan | Zusätzliche Positionsvergleiche je Epoche | Davon natürliche Fragen | Gewicht pro Vergleich |
| --- | ---: | ---: | ---: |
| `quartets` | 0 | 0 | 0 |
| `first`, nur am Anfang der Antwort | 4.605 | 125 | 3 |
| `span`, bis einschließlich der neunten Antwortposition | 13.465 | 809 | 1 |

Gleiche Ziele und nicht überlappende Enden tragen keinen Zusatzterm.
Der Stopp ist selbst ein Ziel. Wir nutzen die vorhandene
[Zuordnungsfunktion](../../src/model/fast_training/language/paired/response.rs)
mit Temperatur 1. Die tatsächliche Mehrgewichtung beträgt 331.560
bzw. 323.160 auf 1.396.392 reguläre Ziele. Bei einem gemeinsamen
Namensanfang können in `span` auch weiter hinten liegende
Entscheidungen Gradienten erzeugen. Das Training erfährt keine
richtigen Antworten aus der Prüfung.

## Vorab festgelegte Entscheidung

Primär vergleichen wir `first` mit `quartets` bei Wortwahl, Änderung,
Beleg und Zahlenvergleich. Alle vier Aufgaben haben im Training
zwei unterschiedliche Ein-Token-Antworten pro Auftragspaar.
Gezählt werden vollständig richtig gelöste Paare mit neuen Inhalten,
je 48 pro Gebiet. Erfolg verlangt mindestens 24 zusätzliche
Paare aus 192 bei vertrauter Formulierung, mindestens acht zusätzliche
Paare bei neuer Formulierung sowie höchstens 24 verlorene
Einzeltreffer netto in den übrigen vier Gebieten über beide Fassungen.
Beide Antworten müssen frei und einschließlich Stopp gelingen.

Sekundär fragen wir, ob `span` auf den übrigen Gebieten mit längeren
Antworten mindestens zwölf zusätzliche vollständige Paare bei
vertrauter Formulierung gegenüber `first` erzielt und bei den ersten
vier Gebieten dabei höchstens sechs Paare verliert. Wir berichten
auch die alte Referenz, alle [ursprünglichen Gesamtziele](dialog-assistant-transfer-protocol.md#vorab-festgelegte-auswertung),
die Kontrollaufgaben, Ressourcen und Fehlversuche. Alle Entscheidungen
gelten für Epoche 24. Es handelt sich um einen einzelnen Pilotstart
mit bereits bekannten Entwicklungsfragen.
