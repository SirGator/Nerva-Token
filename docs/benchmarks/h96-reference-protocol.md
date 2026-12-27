# H96 · Vergleich bei gleicher Trainingsexposition

Festlegung vor der Messung. Wir übernehmen den Wortschatz, alle
256 Trainingsgeschichten und die je 64 Validierungs- und Testgeschichten
von [H95](h95-weighting-protocol.md), einschließlich der Reihenfolge
ab Mischseed 94100. Die lokale [Transformer-Referenz](../../examples/compare/transformer.rs)
erhält denselben ungewichteten Kreuzentropieverlust wie Fast mit
1.000 Neuronen und Gewicht eins. Die drei Seeds sind 13501–13503.
Jeder Lauf trainiert ab zufälliger Initialisierung 1.024 Updates
mit vier Folgen zu 22 Zielen, also 90.112 Zielübergänge.

Der vorhandene kausale Block nutzt RMSNorm, RoPE, einen Attention-Kopf,
Breite 64 und SwiGLU mit Zwischenbreite 256. Lernrate 0,003, AdamW
ohne Gewichtsverfall, Normgrenze 50. Die Breite ergibt eine ähnliche
Größenordnung der Parameter wie beim 1.000er-Fast-Modell.
Wir wählen den letzten Stand unabhängig vom Validierungsverlauf.
Die Validierung erfolgt vor dem Training und alle 256 Updates.
Der Test erfolgt vor und nach Training.

Hauptwerte sind mittlere Nats pro Testziel und die Anzahl von 32
Paaren je Modell mit zwei richtigen Verbvorhersagen. Bei gegebenem
korrektem Präfix entscheidet die höchste Bewertung über alle 135 Tokens.
Wir zählen zusätzlich Einzeltreffer und Paare, bei denen sich der
Vorschlag nach dem Austausch des Tiers ändert. Das Verfahren ist
deskriptiv. Es vergleicht Lernverhalten bei gleicher Datenmenge.
CPU-Zeit, Rechenoperationen und Zustandsbedarf sind eigene Größen.
