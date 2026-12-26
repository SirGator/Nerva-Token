# H86 · Größenkontrollen nach dem Hauptvergleich

Im [Hauptvergleich](h86-protocol.md) stieg die exakte Trefferquote
bei Balanced und Reweighted von 38,68 auf 87,43 %. Wir legen vor den
Kontrollmessungen zwei Anschlussversuche fest. Sie verwenden Fast
mit 48 Trainingsgeschichten und weiterhin sechs Auslesen, die jeweils
eine Kombination ausschließen.

## Auslesebreite und Eingabeenergie

Bei 256 Neuronen prüfen wir zwei Eingabeskalen und zwei Auslesebreiten
in allen vier Kombinationen. Original mit 256 Merkmalen muss jede
Ausgabe der entsprechenden Zeile des Hauptversuchs reproduzieren.

- Original verwendet die bisherige Skala. Matched multipliziert sie
  mit $\sqrt{33/65}$. Das gleicht den Erwartungswert der quadrierten
  Eingabenorm bei der Initialisierung an den des kleineren Modells an.
  Eine Normierung einzelner Wörter findet nicht statt.
- Die volle Auslese nutzt alle 256 Ausgänge. Die eingeschränkte Auslese
  erhält pro Schicht 33, 32, 31 und 32 Merkmale, wie im kleineren Modell.
  Aus einer Schicht mit $N$ Neuronen wählen wir für $k$ Merkmale die
  Indizes $\lfloor(2i+1)N/(2k)\rfloor$ mit $0\le i<k$. Die Auswahl
  ist für Training und Ausgabe identisch und unabhängig von den Daten.
  Alle 256 Neuronen bleiben aktiv.

Das Weglassen von Messkanälen testet den Einfluss des direkten Zugriffs
der Auslese unter genau dieser Auswahl. Es verändert weder den Graphen
noch die Zahl seiner Eingabekanäle. Die Messung kann einen Einfluss von
Netzgröße, Eingabebreite und Topologie nicht vollständig trennen.

## Neue Initialisierungen und Testtexte

Wir wiederholen die Gegenüberstellung von 128 und 256 mit allen
Merkmalen bei ursprünglicher Eingabeskala. Die zehn Seeds 12301–12310
und beide Testmengen sind neu. Für Balanced verwenden wir die nächsten
24 verschiedenen Zwischentexte nach den bereits vergebenen 168. Für
Drawn ziehen wir mit Seed 8610 weitere 24 Texte mit Zurücklegen. Die
48 Trainingsgeschichten bleiben identisch. Wir prüfen, dass kein
vollständiger neuer Zwischentext schon im Training oder den bisherigen
Testmengen vorkam.

Wie im Hauptvergleich werden 144 Ausgaben pro Initialisierung und
Ablenkungsart bewertet. Der Größenbefund gilt als wiederholt, wenn bei
Balanced mindestens acht der zehn neuen Initialisierungen wenigstens
fünf Prozentpunkte gewinnen. Drawn bleibt eine zusätzliche Diagnose.
