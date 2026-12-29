# Verbessern gemeinsame Gradienten für umgekehrte Namen die Reihenfolge?

Im [Versuch zur Reizdauer](dialog-lexicon-speed-protocol.md)
treffen zwei Takte mit verschiedenen Trainingsbuchstaben 35/512
neue Ausdrücke, aber kein Umkehrpaar vollständig. Der häufigste
Fehler ist die Wiederholung eines der beiden Buchstaben (370/512).
Wir üben deshalb für jede der 2.688 Trainingsfragen mit einem
neuen Zweiernamen dieselbe Formulierung ein zweites Mal mit
vertauschten Buchstaben. Beide Antworten werden vollständig
supervidiert. Kein Hinweis auf den Namen gelangt in den Graphen.

Die beiden Bedingungen enthalten dieselben 10.752 Zeilen, dieselbe
Eingabe- und Zielverteilung sowie dasselbe Vokabular aus den 5.376
gemeinsamen Fragen. In jedem Batch sind 16 solche Fragen, acht
Zweierfragen und acht Umkehrungen. Im ersten Lauf stehen die
jeweils passenden Umkehrungen im selben Batch. Im Kontrolllauf
verschieben wir die acht zusätzlichen Zeilen zyklisch um einen
halben Durchlauf. Die Reihenfolge wiederholt sich in allen 18
Epochen. Beide Varianten verwenden den Graphstart 16464, zwei
Takte, denselben dreiphasigen Entwicklungsplan und 6.048 Updates.

Für einen positiven ersten Befund verlangen wir mindestens **26 von
256 zusätzlich vollständig gelöste Umkehrpaare** im gemeinsamen
Batch gegenüber der Verschiebung und weiterhin mindestens 160
von 256 richtigen Ausdrücken mit neuen Kombinationen vertrauter
Begriffe. Wir berichten außerdem die Zahl einzelner Treffer,
Verdopplungen und Vertauschungen. Das ist eine Entwicklungsprüfung
auf schon verwendeten Aufgaben. Der Vergleich mit dem früheren
Training hat mehr Beispiele und eine andere Reihenfolge.
