# Prüfplan für die zustandsabhängige Aktualisierung

Der Entwicklungsversuch 16452 hat fünf Einstellungen. Neben der
[unveränderten Referenz](dialog-practice.md) laufen die Startwerte
(r, a, c) = (0, 0, 0), (−1, 4, −0,5), (0, 8, −2) und (3, −4, 0,5)
der [gemeinsamen Zellregel](../neural-dialog.md).
Die ersten beiden Messungen mit veränderter Dynamik sind bekannt.
Wegen 87/96 richtiger Ausdrücke gegenüber 4/96 bei der Referenz
wählen wir **(−1, 4, −0,5)** für die Bestätigungsreihe. Die letzten
beiden Messungen des Entwicklungsversuchs können diese Wahl nicht mehr
verändern. Auch die Schwäche ist bereits sichtbar. In der neuen
Satzform gelingen beiden Modellen 0/36 Ausdrücke.

## Unabhängige Graphen

Sechs zusätzliche Initialisierungen 16453 bis 16458. Je Graph ein
Lauf ohne Zellregel und einer mit den gewählten Startwerten. Die
Reihenfolge der beiden Läufe wechselt zwischen den Graphen.
Beide verwenden dieselben 6.130 Trainingsbeispiele, denselben Seed
für Aufbau und Reihenfolge, die drei Trainingsphasen mit 12 Durchgängen,
Batchgröße 16, höchstens 512 Bytepaar-Zusammenführungen, 160 Kernzellen,
Grad 40, drei Schritte, Lernrate 0,008, `plastic --initial-memory 0.65`.
Die Vergleichsvariante ergänzt `--cell-gate -1 4 -0.5`. Keine Auswahl
einer Epoche nach Prüfergebnissen. In allen Fällen bleiben
Ein- und Ausgabe die festen Neuronen des Graphen.

Primärer Wert sind die **exakt generierten 96 Python-Ausdrücke** mit
neuen Kombinationen aus bekannten Symbolen und Zahlen. Wir verlangen
einen Gewinn in allen sechs Paaren und im Mittel mindestens zehn
zusätzliche Treffer pro 96. Als Einheit dient eine Initialisierung,
da alle dieselben Eingaben sehen. Diese Prüfung misst Reproduzierbarkeit
auf derselben Aufgabensammlung und sagt nichts über unbekannte
Programmiersprachen aus. Sekundär berichten wir über alle 786 neuen
Kombinationen, 738 neue Formulierungen, die darin enthaltenen 36 neuen
Ausdrucksfragen, JSON, Abbrüche und Ressourcen. Bei weniger als 18/36
richtigen Ausdrücken mit neuem Wortlaut im Mittel gilt der Sprachtransfer
in diesem Versuch als unzureichend, auch wenn das primäre Kriterium erfüllt ist.

Die unabhängige Assistentenprüfung bleibt von der Auswahl getrennt.
Ein späterer Wiederholungstest gilt gemäß Protokoll als Regression.
Eine allgemeinere Prüfung erfordert eigene, bislang ungesehene Fragen.
