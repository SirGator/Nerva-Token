# Wirkt die neue Übertragung auf die Kombination zweier Reize?

Bei der [ersten Kreuzung](direct-interaction.md) war die Entscheidung
des direkten Sprachmodells fast vollständig durch die Summe zweier
einzelner Beiträge erklärbar. Die [positiv gerichtete Übertragung](direct-local-cutoff.md)
hat später die Textvorhersage verbessert. Wir prüfen, wie viel der
Vorhersage jetzt auf der nichtadditiven Verbindung von letztem Reiz
und Vorgeschichte beruht.

## Festgelegte Vergleiche

Wir verwenden die gespeicherten Graphen 16418 bis 16425 mit
direkten Tokenneuronen. Es gibt keine neuen Trainingsschritte.

* S verwendet die ursprüngliche vorzeichenbehaftete Übertragung.
* P übernimmt genau die gewählten Partner von S und aktiviert die
  Schwelle beim gemeinsamen Training.
* F aktiviert die Schwelle bereits bei der lokalen Bildung.
  Wir halten Geburtszeit, Vorzeichen und Empfänger fest und verwenden
  alle vier Kombinationen aus lokaler oder zufälliger Wahl der
  erregenden und hemmenden Quellen.
* In S, P und F mit beiden lokalen Quellen unterdrücken wir zusätzlich
  beim Auswerten die kurzfristige synaptische Schreibstärke.

Wir verwenden je Graph und Bedingung dieselben 2.304 echten Ziele auf
den drei bekannten Validierungsbüchern. Je acht Vorgeschichten werden
mit den acht letzten Reizen gekreuzt. Nur die Diagonale hat Zielwerte.
Wir vergleichen die zentrierten Ausgabewerte mit ihrer additiven
Projektion wie im ursprünglichen Versuch. Auch die eingefrorenen
Zählmodelle zum Vergleich bleiben gleich.

Als Hauptmaß dient der Verlustanstieg in Nats pro Ziel beim Entfernen
der Wechselwirkung. Wir verlangen für P mindestens 0,02 Nats Zuwachs
dieses Maßes gegenüber S im Mittel, positive Differenzen auf mindestens
sechs Graphen und allen drei Büchern sowie einen geringeren nativen
Verlust im Mittel. Die isolierte Bedingung P ist vorab gewählt,
weil ihr Wachstum mit S übereinstimmt. Für F berichten wir zusätzlich
die Unterschiede der vier Partnerwahlen, für alle Varianten den
Restanteil der Variation, die Änderung der Gewinner und der Treffer.
Ein gestiegener Restanteil allein gilt nicht als Qualitätsgewinn.
Die Ergebnisse messen das Verhalten in der kleinen bekannten
Stichprobe, keine freie Langtextgenerierung.
