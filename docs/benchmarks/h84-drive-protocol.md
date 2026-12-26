# H84 · Antrieb und Abruf nach langer Ruhe

**Explorative Anschlussdiagnose nach der [Hauptmessung](h84.tsv).**
Nach 16 ruhigen Schritten liegt die mittlere Amplitude bei ungefähr
$10^{-7}$. Der feste Lesekopf erreicht für den alten Wert ein Drittel.
Die Diagnose prüft zwei getrennte Fragen.

1. Reicht eine gleichmäßige neuronale Grundaktivierung, um den vorherigen
   Wert ohne weiteren Eingabereiz auszulesen?
2. Tragen die Synapsenspuren noch Information, wenn die Aktivität völlig
   abgeklungen ist? Dazu variieren wir erst nach 64 Schritten den Reiz.

## Gleiche Daten und Zeiten

Wir verwenden [H84](h84-protocol.md) mit denselben zehn Initialisierungen,
drei Kontextgruppen, zwei Ablenkungsarten, 972 Folgen und der gleichen
Schreibregel bis einschließlich des Abschlusswertes. Ab Zeitpunkt 0
sind die Spuren in allen Zweigen eingefroren. Wir wählen eine kleine
gleichmäßige Verschiebung der Voraktivierung aller Neuronen von +0,01.
Es gibt keine Suche über die Stärke. Sie ist unabhängig von Rolle, Fall,
Inhalt und Position des Neurons.

| Arm | Bias bei der Aufnahme | Bias ab der Pause |
|---|---:|---:|
| Rest | 0 | 0 |
| Tonic | 0,01 | 0,01 |
| Late | 0 | 0,01 |

Nur Tonic enthält den zusätzlichen Antrieb von Anfang an. Er kann bereits
die aufgenommenen Spuren verändern. Late ist ein externer Eingriff am
Beginn der Pause, um die Wirkung auf den Abruf bei gleichen Startspuren
zu isolieren. Er liefert keinen inhaltlichen Hinweis. Weder Graphgewichte
noch Eingabeskala werden neu kalibriert.

## Pause

Wir messen Start, dann den Verlauf ohne weitere Eingabe wie in H84.
Die zeitlich gemeinsame Auslese wird für jeden Arm neu trainiert, mit
Start und Schritt 4, 8, 16, 32, 64 bei aktivem Lesen über beide
Ablenkungsarten. Wir berichten 16 und 64 mit Lesen (Quiet) und bei
ab Beginn der Pause ausgeschaltetem Lesen (Off). Eine zweite Auslese
wird wie in H84 je Messpunkt separat trainiert. Für Rest müssen die
entsprechenden Ergebnisse der Hauptmessung reproduziert werden.

## Späte Abfrage

Vom Zustand mit aktivem Lesen bei Schritt 64 lassen wir weitere vier
Schritte laufen. Alle Abfragen haben dieselbe Dauer. Es gibt vier
Eingaben, jeweils einen vollständigen Rechteckpuls oder gleich langes
Warten. Wir vergleichen den passenden Schlüssel (Key), den zweiten
Schlüssel (Other), einen in allen Fällen identischen Marker (Marker)
und weiterhin keine Eingabe (Wait).

- Ohne Zusatz bleiben Aktivität und Lesen erhalten.
- Off schaltet das Lesen ausschließlich in den letzten vier Schritten ab.
- Reset setzt direkt vor der Abfrage die neuronale Aktivität auf null.
  Die gespeicherten Spuren bleiben bitgenau erhalten.
- ResetOff kombiniert beides. Ohne nutzbare Vorgeschichte müssen die
  Trefferquoten über die vollständig gekreuzten Fälle exakt ein Drittel
  pro Wert und ein Neuntel für beide zusammen ergeben. Das gilt auch
  bei Rest und WaitReset, wo kein Antrieb die Spuren sichtbar macht.

Für die späte Abfrage trainieren wir ein eigenes gemeinsames Kopfpaar
je Arm über die vier Eingaben bei aktivem Lesen ohne Reset. Es sieht
beide Ablenkungsarten und 5.184 Trainingszeilen je Durchgang.
Dasselbe Paar wertet sämtliche 16 Endbedingungen auf den Testkontexten
aus, ohne Kenntnis der Bedingung. Die separate Auslese bleibt als zweite
Messung erhalten. Die gemeinsame späte Auslese ist von der zeitlich
gemeinsamen Auslese der Pause getrennt, weil deren Training keinerlei
Schlüsselabfragen enthält. Wir vergleichen die Eingriffe jeweils bei
gleichem Kopf. Die späte Abfrage zählt nicht als autonome Reaktivierung.
Es gibt keine Änderung der H84-Entscheidung.
