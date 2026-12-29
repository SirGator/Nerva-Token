# Prüfplan für Lernrate und Zeitpunkt der Stabilisierung

Die [erste Messung](dialog-words-phases.md) verändert bei denselben
2.448 Updates die Summe der Lernraten um den Faktor 27/19. Wir
trennen deshalb den Zeitpunkt der Phasenwechsel von der Summe der
vorgegebenen Lernraten.

20 neue Starts (16708–16727), unveränderte Folge XU mit 24 Folgen
pro Batch, je Start identische Reihenfolge. Die erste Hälfte übt
verschiedene Werte, die zweite alle Belegungen. Ein Takt je Zeichen
und zwei freie Takte vor der Antwort. Anfangs 54 Neuronen, 945
Synapsen. Vier Lernratenverläufe, gekreuzt mit fester oder plastischer
Struktur und Schreibstärke 0,65 oder null. Insgesamt 320 Graphen.

| Verlauf | Ende Entwicklung | Ende Stabilisierung | Anfangsrate | Summe |
|---|---:|---:|---:|---:|
| Früh, klein |612|1224|0,005|5,814|
| Spät, klein |1224|1836|0,005 × 19/27|5,814|
| Früh, groß |612|1224|0,005 × 27/19|8,262|
| Spät, groß |1224|1836|0,005|8,262|

Die Summe ist die nominelle Schrittweite. Adaptive Optimierung,
Begrenzungen und die tatsächlichen Gradienten bestimmen den realen
Parameterweg. Beim plastischen Graphen ändert sich auch der
Zeitraum für Wachstum und lokale Lernregeln. Den reinen Zeitvergleich
führen wir deshalb mit fester Struktur.

**Primär** vergleichen wir spät gegen früh bei großer Summe, fester
Struktur und Schreibstärke 0,65. Wir fordern mindestens 48 zusätzliche
vollständig gelöste Umkehrungen von 240, einen Gewinn bei mindestens
zwölf der 20 Starts und mindestens 2.280 von 2.400 weiteren Gruppen.
Alle acht Antworten eines Paares müssen einschließlich Punkt stimmen.

**Sekundär** prüfen wir bei gleicher fester Struktur und Schreibstärke
den Effekt der größeren Summe mit frühem Wechsel. Gleiche Schwellen
wie beim primären Vergleich. Der zweite Zeitvergleich mit kleiner Summe
sowie die Varianten mit struktureller Entwicklung oder ohne Schreiben
sind explorativ. Ein Erfolg betrifft die hier geübte Operation auf
neuen Zeichenpaaren. Er lässt keinen Schluss auf die Sprachqualität zu.
