# Behalten lokal entwickelte Schaltungen einen Hinweis über eine Pause?

Die [neue Schreibregel](direct-local-bounds.md) hält lange Folgen kurzer
Aufgaben aus. Wir trennen die Dauer der Sitzung vom nötigen Abstand
zwischen den beiden Hinweisen. Eine Pause besteht aus echten Schritten
des Graphen ohne Eingabe. Vier Schritte dauern so lange wie ein Wort.
Kein neues Neuron und keine neue synaptische Funktion.

## Auswahl auf 15980 bis 15985

Wie bisher zwei entgegengesetzte Zuordnungen je Graph, vier Wörter
bzw. Zeichen pro Trainingssatz, vier Ticks pro Wort. Entwicklung über
1.024 Epochen mit denselben zwölf Übergängen und derselben Anzahl von
Möglichkeiten zum Wachsen. Der Vergleich benutzt die bisherige Regel
für die Ausbildung und `signed` für den fortlaufenden Betrieb.

Wir variieren den Eigenanteil vor tanh gleichmäßig für alle Eingangszellen
(0,30, 0,45, 0,60, 0,75, 0,90) und für alle 246 inneren Zellen
(0,30, 0,50, 0,70). Ausgabezellen bleiben bei 0,30. Ausbildung entweder
ohne Pause oder mit einem Abstand von 0, 4, 1, 3 und 2 Ticks im Wechsel
von Epoche zu Epoche. In einer Epoche gilt der Abstand für alle
Wortübergänge und alle Beispiele. Lernpartner bleiben die Reaktion
vor der Pause und das physische Echo des Folgeworts. Wir zählen die
zusätzlichen Schritte. Bei gleicher Wortzahl steigt der Aufwand.

Je Einstellung 64 Aufgaben ohne Neustart pro Abstand 0, 1, 2 und 4
zwischen Farbe und Anweisung, in der [bisherigen Reihenfolge](direct-local-series.md).
Zwei freie Ausgaben. Jede falsche Farbe oder jeder fehlende Punkt zählt
als Fehler. Ein Gleichstand beendet die Reihe, die restlichen Aufgaben
zählen als Fehler. Auswahl nach kleinster Trefferzahl über die vier
Abstände, danach Gesamttreffern, vollständigen Graphen über alle vier
Abstände und Summe der modellierten Wahrscheinlichkeiten der richtigen
Zweierfolgen. Bei Gleichstand zuerst weniger Ticks, kleinere innere
und kleinere Eingangsrückwirkung. Nur die beiden letzten Abstände
8 und 16 bleiben der Prüfung vorbehalten.

## Prüfung auf 15986 bis 16005

256 Aufgaben je Abstand 0, 1, 2, 4, 8 und 16, getrennte Sitzungen.
Für jeden Abstand vergleichen wir die Wahl mit den drei Kombinationen
aus gewählten bzw. bisherigen Eigenanteilen und beiden Arten der
Ausbildung, mindestens mit der unveränderten Referenz. Bei gleichen
Einstellungen führen wir jeden Lauf nur einmal aus.

Ziel bei vier Ticks sind mindestens 95 % vollständige Antworten,
mindestens 16 von 20 Grundgraphen mit je ≥244/256 pro Zuordnung und
mindestens zehn Prozentpunkte Gewinn gegen die alte Einstellung bei
mindestens 14 positiven Graphdifferenzen. Ohne Pause verlangen wir
ebenfalls mindestens 95 %. Wir berichten die Qualitätskriterien getrennt.

Wir lassen bei der Wahl für alle Abstände die Spuren nach jedem Tick
löschen und setzen in einer weiteren Kontrolle nach dem ersten Hinweis
nur die neuronalen Zustände und Zeitgeber zurück. Bei vier und null Ticks
testen wir zusätzlich die Blockade der neu gewachsenen erregenden
oder hemmenden Kontakte und vier Vertauschungen der hemmenden Quellen.
Für die spezifische Wirkung der hemmenden Quellidentität erwarten wir
bei vier Ticks mindestens drei Prozentpunkte Vorteil der mittleren
Wahrscheinlichkeit der richtigen Folge gegenüber den Vertauschungen
mit mindestens 14 positiven Graphen. Der Vergleich mit gelöschten
Spuren verlangt für einen Vorteil der Spuren mindestens fünf Punkte
mehr vollständige Antworten bei 14 positiven Graphen. Alle Tests
bleiben auf diese fünf Zeichen beschränkt.
