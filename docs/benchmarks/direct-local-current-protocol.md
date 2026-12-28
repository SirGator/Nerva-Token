# Welche Ströme erreichen die Ausgabe tatsächlich?

Die [Wahl der erregenden Quellen](direct-local-polarity-books.md)
half beim gemeinsamen Training stärker als die Wahl der hemmenden.
Das erlaubt keine Folgerung über die funktionale Rolle nach dem
Training. Insbesondere können tanh-Zellen negative Aktivität annehmen.
Das Vorzeichen des ankommenden Stroms kann deshalb vom Vorzeichen
des Kontakts abweichen.

## Eingriff nach dem Training

Wir verwenden alle acht fertigen Graphen mit lokaler Wahl beider
Quellen, zufälliger Wahl beider Quellen sowie mit festem Graphen
und frühem Nullstart. Auf denselben vier Testbüchern betrachten wir
jeden vierten Prüfblock ab Index null, je 128 Blöcke mit je 22 Zielen.
Es gibt keine neue Auswahl oder Optimierung. Das ist eine Diagnose
auf bereits ausgewerteten Texten.

1. Wir zerlegen am letzten neuronalen Schritt jedes Tokens den
   tatsächlichen Strom in jede Ausgabe nach Typ E oder I sowie nach
   Richtung positiv oder negativ. Betrag, Quellaktivität, weiche
   Übertragung und schnelle Spur folgen der nativen CPU-Dynamik.
   Das Auslassen jeweils einer Gruppe vor der Aktivierungsfunktion
   wird bei gleicher Vorgeschichte berechnet. Die vollständige
   Rekonstruktion muss für jedes der 135 Logits bis auf 0,0001 mit
   dem normalen Ergebnis übereinstimmen.
2. Wir sperren die I-Synapsen aus dem Kern zu den Ausgaben für den
   ganzen Block und lassen die normale Dynamik einschließlich
   Rückkopplung, Ausgabebias und Gedächtnisspuren neu laufen.
3. Wir melden den Anteil umgekehrter Ströme an der Summe der
   absoluten Ströme je Typ. Ab zehn Prozent über alle ausgewerteten
   Stellen und mindestens zehn Prozent auf sechs von acht Graphen
   werten wir die Umkehr als relevant für die Begriffswahl.

Der Hauptvergleich gilt dem lokalen Modell. Ein Verlust von
mindestens 0,005 Nats durch I-Sperre mit Mehrverlust auf sechs von
acht Graphen und drei von vier Büchern gilt als funktionaler Beitrag,
getrennt für einen Schritt und den Block. Die vier Stromgruppen,
Top 1 und die anderen Modelle dienen der Diagnose. Ein großer
Verlust durch eine Sperre kann auch auf ein gestörtes Gleichgewicht
hindeuten. Er misst die Abhängigkeit des ausgebildeten Systems von
diesen Kontakten. Ein gleich gut neu trainierbares Modell ohne I
wird damit weder bestätigt noch ausgeschlossen.
