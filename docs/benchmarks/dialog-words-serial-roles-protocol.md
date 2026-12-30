# Hilft der direkte Vergleich beider Aufträge beim Schreiben?

Der erste Zwischenstand des [Zeitvergleichs](dialog-words-serial-tempo-protocol.md)
mit Rückwirkung nach jedem eigenen Zeichen löst 35 von 1.770
Vierergruppen in einem Graphen. Beim zweiten Start sind es 17.
Wir verwenden dieses feste Zeitschema für den nächsten Pilotversuch.
Der Zeitvergleich wird vollständig ausgewertet. Die Auswahl der
Bedingung beruht auf den ersten beiden Starts.

## Ein Vergleich mit gleichem Inhalt

Die vier Fragen jeder Gruppe sind in derselben Reihenfolge vorhanden.

| Zeile | Reizfolge | Ziel |
|---|---|---|
| 0 | `ABC\|DEF1` | `ABC.` |
| 1 | `ABC\|DEF2` | `DEF.` |
| 2 | `DEF\|ABC1` | `DEF.` |
| 3 | `DEF\|ABC2` | `ABC.` |

Das Beispiel zeigt das Prinzip. Die tatsächlichen Wörter folgen
der [festen Einteilung](dialog-words-serial.md). Jeder der vier
Startwerte 17035 bis 17038 erhält dieselben 4.720 Pakete, Gewichte
zu Beginn und drei Trainingsphasen. Die Reihenfolge und der Inhalt
der Pakete bleiben vollständig gleich. Jedes Eingabezeichen dauert
einen Takt und das Netz erhält zwei zusätzliche Takte nach der
Ziffer und nach jedem eigenen Buchstaben. Der Punkt ist ein Ziel.
Das Netz hat bei der Prüfung keinen Zugriff auf die Vergleichspaare.

Zu jeder überwachten Buchstabenposition mit verschiedenen Zielen
kann ein [Zusatzverlust](dialog-words-serial-margins.md) beitragen.
Wir kreuzen zwei Arten von Gegenüberstellungen mit zwei
Auswertungen des Vorsprungs.

* `cue` vergleicht Zeile 0 mit 1 sowie 2 mit 3. Es wechselt nur
  die Ziffer.
* `order` vergleicht Zeile 0 mit 2 und 1 mit 3. Es wechselt nur
  die Reihenfolge der Wörter.
* `assignment` bewertet die Summe der beiden gewünschten
  Vorsprünge. `separate` bewertet sie einzeln wie im
  [mathematischen Vergleich](https://github.com/SirGator/NERVA_Math/blob/48fc58d/docs/response-margins.md).

Alle vier Kombinationen verwenden die ersten drei Antwortpositionen
mit Gewicht eins und Temperatur eins. Je Start gibt es 144.000
verschiedene Zielvergleiche einschließlich Wiederholungen.
Die Kontrolle `feedback` aus dem Zeitvergleich hat dieselben
453.120 Zielereignisse, 2.152.320 neuronalen Takte und keinen Zusatz.

## Ziele vor dem Vergleich

Wir prüfen primär `cue-separate`. Gegenüber `order-separate`
und gegenüber der Kontrolle sind jeweils mindestens 708 zusätzliche
vollständige neue Gruppen und ein Gewinn bei mindestens drei der
vier Startwerte erforderlich. Der [absolute Maßstab](dialog-words-serial-selection-protocol.md)
von 3.540 neuen und 5.664 bekannten vollständigen Gruppen und je
708 neuen bei drei Starts bleibt erhalten. Zusätzlich berichten wir
den Einfluss der Auswertung, den Anfang bei verschiedener Ziffer,
die beiden Wörter einzeln und den Aufwand. Die Stichprobe erlaubt
keine Bestätigung über diese Startwerte hinaus.
