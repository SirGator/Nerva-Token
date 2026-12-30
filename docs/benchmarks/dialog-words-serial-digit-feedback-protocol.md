# Warum wiederholt das Netz eine bereits ausgegebene Ziffer?

Im [ersten Versuch](dialog-words-serial-digits.md) gehören 1.221
der 1.566 ersten Fehler an der zweiten Stelle zur Wiederholung
der richtigen ersten Ziffer. Diese Zahlen sind bekannt. Offen ist
der Einfluss des rückgeführten ersten Zeichens. Ein Vorbild für die
Trennung von Eingabeposition und Störung bei der Antwort ist die
[Untersuchung zum unmittelbaren Wiedergeben von Ziffernfolgen](https://www.sciencedirect.com/science/article/pii/S0749596X01928050).
Wir prüfen eine konkrete Ursache im trainierten Modell.

## Eingriff vor dem Auslesen

Wir verwenden alle vier eingefrorenen `swap`-Netze und ihre je
2.000 ungeübten Fragen. Die erste Wahl folgt bei Takt 13. Von
diesem identischen Ausgangspunkt vergleichen wir am Takt 16 die
zweite Wahl unter elf Bedingungen. Entweder verstreichen drei
Takte ohne Reiz, oder eine der zehn Ziffern wirkt einen Takt
und es folgen zwei Leertakte. Wir erfassen auch die erste Wahl und
die beiden Zwischenschritte mit korrektem Reiz und mit Stille.
Wir ändern keine Gewichte, Ausgaben oder neuronalen Zustände
nachträglich. Jede Bedingung erhält einen eigenen vollständigen
Durchlauf.

## Geplante Auswertung

Primär betrachten wir die 3.508 von 4.032 Folgen mit vier
verschiedenen Ziffern, bei denen die erste Entscheidung schon
stimmt. Das verhindert, dass eine falsche erste Wahl die Beurteilung
verzerrt. Für eine Erklärung durch störende Rückwirkung verlangen wir
mit Stille mindestens 351 zusätzliche richtige zweite Ziffern und
einen Gewinn in mindestens drei Netzen. Außerdem zählen wir, wie
oft Stille eine der 1.221 Wiederholungen korrigiert, wie viele
bestehende Treffer dabei verloren gehen und ob der Vorsprung der
zweiten über die erste Ziffer steigt oder fällt.

Bei den gleichen Fragen unterscheiden wir die sechs Ziffern, die
gar nicht vorkommen, von der richtigen Rückgabe. Wir mitteln ihre
Treffer pro Frage und berichten die Häufigkeit, mit der dieser
Fremdreiz selbst die nächste Wahl gewinnt. Die Kontrollgruppe mit
zwei gleichen ersten Ziffern prüft gewollte Wiederholungen.
Bei einer richtigen ersten freien Wahl muss die zweite Wahl mit
korrekter Rückgabe exakt mit der archivierten Antwort übereinstimmen.
Für die beiden früheren Takte prüfen wir die Gleichheit aller
Ausgabewerte nach Stille und richtigem Reiz.
