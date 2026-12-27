# Viele Signalwege bei geringer Empfindlichkeit für Eingaben

Bei drei der sechs untrainierten Graphgrößen liegen die Ausgabezellen
am elften Token fast vollständig im Sättigungsbereich. Die Änderung
des Eingabetokens hat dort sehr geringe Auswirkungen auf die Verteilung.
Die [geplanten Eingriffe](direct-response-protocol.md) zeigen, dass
die Rückkopplung der Ausgabeneuronen und die Verbindungen innerhalb
des Kerns gemeinsam dazu beitragen können.

## Ergebnis am elften Token

Alle Zellen verwenden tanh. Die Sättigung gibt den Anteil der
Ausgabeaktivitäten mit Betrag mindestens 0,95 an. Die letzten vier
Spalten zeigen, wie stark sich die um gemeinsame Verschiebungen
bereinigten Logits durch das Auswechseln eines einzigen Tokens ändern.
Es sind die Mittelwerte der quadratischen Mittelwertwurzeln über drei
Starts. Pro Start liegen 16 Paare bei identischer Vorgeschichte vor.
Die erste Spalte der Empfindlichkeit entspricht dem intakten Graphen.
Die nächste trennt die Synapsen von der Ausgabe in den Kern. Danach
folgen die Trennung der Kernverbindungen und die gemeinsame Trennung.

| Zellen | Synapsen | Sättigung intakt | Intakt | Ohne Rückkopplung | Ohne Kernverbindungen | Beide getrennt |
|---:|---:|---:|---:|---:|---:|---:|
| 526 | 16.000 | 98,78 % | 0,03916 | 0,77743 | 0,19351 | 0,76995 |
| 526 | 32.000 | 100 % | 0,00000014 | 0,01272 | 0,00000194 | 1,30190 |
| 1.000 | 16.000 | 0 % | 0,54392 | 0,54257 | 0,54333 | 0,54259 |
| 1.000 | 32.000 | 100 % | 0,00458 | 1,00097 | 0,04734 | 1,00016 |
| 1.730 | 16.000 | 0 % | 0,37539 | 0,37526 | 0,37465 | 0,37455 |
| 1.730 | 32.000 | 0 % | 0,34423 | 0,73620 | 0,70971 | 0,73549 |

Beim Graphen mit 526 Zellen und 16.000 Synapsen steigt die Sättigung
von 0 % am vierten über 33,09 % am achten auf 100 % am sechzehnten
Token. Ohne die Rückkopplung bleibt die Ausgabe am elften Token unter
der Grenze. Beim kleinsten Kern mit doppelter Synapsenzahl verbleiben
sogar nach jeder Einzelunterbrechung sämtliche Ausgabezellen im
Sättigungsbereich. Erst die gemeinsame Unterbrechung löst diesen Zustand.
Das zeigt, weshalb eine Einzeländerung hier leicht unterschätzt wird.

Die Messung betrifft die Initialisierung und die Stärke der Antwort.
Große Änderungen können auch falsche Vorhersagen erzeugen. Die
Untersuchung begründet einen Vergleich von Startgewichten, bei dem
alle Verbindungen weiterhin trainierbar bleiben. Sie liefert keine
Begründung, die Rückkopplung dauerhaft zu entfernen.

## Nachvollziehen

Die [1.296 Zeilen](direct-response.tsv) enthalten neun Zeitpunkte,
zwei Regionen und 72 Kombinationen aus Graph, Start und Eingriff.
Vor der Intervention stimmen alle Aktivitäten des jeweiligen Paares
überein. Gesamte Prozesslaufzeit 35,35 s bei bis zu sechs parallelen
CPU-Prozessen, maximale RSS eines Prozesses 47.204 KiB.

~~~bash
python3 -B docs/benchmarks/tools/direct_response.py
python3 -B docs/benchmarks/tools/direct_response.py --report docs/benchmarks/direct-response.tsv
~~~
