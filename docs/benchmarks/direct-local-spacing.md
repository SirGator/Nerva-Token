# Die lokale Regulation verschiebt das Verb an die richtige Stelle

**319 von 320 Sätzen ab Tiername** sind bei Wahl des jeweils stärksten
Ausgangs vollständig richtig. Mit den [bisherigen Einstellungen](direct-local-distribution.md)
sind es auf denselben Graphen 82. Die Zahl verfrühter Tierverben
sinkt von 238 auf eins. Die verbesserte Einstellung ohne Pause zwischen
neuen Kontakten liefert ebenfalls 319 Treffer. Der Effekt der Pause
erfüllt das eigene Kriterium nicht.

## Was die Zelle lernt

Wir vergleichen die Aktivität f der Ausgabezelle mit der Reaktion z
des gleichnamigen Eingangs beim nächsten Wort. Die Kontaktwahl und
die Korrektur der Beträge nutzen die Kovarianz von Quellaktivität x
mit c · z − f unter Berücksichtigung der Quellpolarität. Der
intrinsische Grundstrom der Ausgabezelle wird in Richtung des
Mittelwerts von a · z − f verschoben. Die Rate dieser Anpassung
bleibt 0,1. Geändert werden der Sollwertfaktor a, der
Kopplungsfaktor c und die Häufigkeit zulässiger Neubildung.
Diese Größen sind für alle Zellen und Zeitpunkte gleich.

Auf den fünf Entwicklungsgraphen werden **nur die geübten Sätze**
ausgewertet. Das [Protokoll](direct-local-spacing-protocol.md)
wählt Abstand 4, c = 1 und a = 0,5. Alle 80 Fortsetzungen ab Tier
verwenden eines der drei geübten Modalverben und enden korrekt. Alle
240 geübten Anfänge mit vorgegebenem Modalverb werden richtig ergänzt.
256 Durchgänge, 18.432 Übergänge je Modell, 214 mögliche Quellen und
höchstens 16 neue Verbindungen je Ausgang.

## Bestätigung auf 20 neuen Graphen

Zwei getrennte Wörterbücher je Start. Ab dem Tier sind alle vier
Modalverben gültig, auch das jeweils zurückgehaltene. Ein Paar zählt,
wenn nach dem unbekannten Anfang Verb und Punkt bei **beiden** Zuordnungen
richtig sind. Beide Treffermaße verwenden die stärkste Aktivität.
Die Wahrscheinlichkeiten verwenden für alle Bedingungen den früher
bestimmten Temperaturfaktor 0,09375. Alle 21 Ausgänge bleiben verfügbar.

| Abstand | c | a | Ab Tier / 320 | Verb zu früh | Neue Paare / 160 | P ab Tier | P ab neuem Anfang |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0,5 | 0,1 | 82 | 238 | 159 | 53,85 % | 95,61 % |
| 1 | 0,5 | 0,5 | 293 | 7 | 142 | 78,02 % | 83,40 % |
| 1 | 1 | 0,1 | 165 | 147 | 147 | 60,20 % | 88,77 % |
| 1 | 1 | 0,5 | 319 | 1 | 160 | 96,42 % | 98,61 % |
| 4 | 0,5 | 0,1 | 67 | 253 | 160 | 52,56 % | 96,72 % |
| 4 | 0,5 | 0,5 | 303 | 7 | 150 | 79,17 % | 86,73 % |
| 4 | 1 | 0,1 | 182 | 128 | 154 | 63,19 % | 91,79 % |
| 4 | 1 | 0,5 | **319** | **1** | **160** | **96,02 %** | **98,74 %** |

Der höhere Mittelwertfaktor allein hebt die Zahl vollständiger Sätze
ab Tier bei Abstand 1 von 82 auf 293. Bei den unbekannten Anfängen
gehen dabei 17 Paare verloren. Erst die gemeinsame Einstellung erreicht
beide hohen Trefferquoten. Ohne Temperaturanpassung beträgt die
Wahrscheinlichkeit beim freien Ziehen in der ausgewählten Variante
nur 1,56 % ab Tier und 3,99 % ab neuem Anfang. Die Anpassung beeinflusst
die Rangfolge nicht.

## Welche Pfade sind wirksam?

| Eingriff an der ausgewählten Variante | Ab Tier / 320 | Neue Paare / 160 | P ab Tier |
|---|---:|---:|---:|
| Keiner | 319 | 160 | 96,02 % |
| Zufällige Quellwahl beim Lernen | 0 | 0 | 0,23 % |
| Neue E gesperrt | 0 | 0 | 0,04 % |
| Neue I gesperrt | 311 | 155 | 91,53 % |
| Grundstrom im Test auf null | 0 | 148 | 0,04 % |
| Keine neuen Kurzzeitspuren | 319 | 160 | 96,02 % |
| I vertauscht, Lauf 1 | 306 | 153 | 89,42 % |
| I vertauscht, Lauf 2 | 297 | 151 | 87,57 % |
| I vertauscht, Lauf 3 | 303 | 153 | 88,39 % |
| I vertauscht, Lauf 4 | 296 | 156 | 87,77 % |

Gegenüber dem Mittel der Vertauschungen steigt die Wahrscheinlichkeit
ab Tier um 7,73 Prozentpunkte. Der Vorteil besteht auf jedem der 20
Graphen. Auch die vollständige Sperre der neuen I-Kontakte verschlechtert
das Ergebnis. Die Sperre der Grundstromkorrektur nach dem Training
führt in allen 320 Fällen zur vorzeitigen Verbwahl. Die Zellpolarität
bestimmt das Vorzeichen des Gewichts, während die Aktivität einer
tanh-Zelle beide Vorzeichen annehmen kann.

Der Median aktiver neuer Kontakte beträgt 179 E und 157 I bei Abstand
4 gegenüber 205 E und 130 I bei Abstand 1 und gleichen übrigen
Parametern. Die Struktur unterscheidet sich trotz gleicher Trefferzahl.
Der [Lean-Beweis zur lokalen Korrektur](https://github.com/SirGator/NERVA_Math/blob/9759804/src/NERVA/Development/LocalResidual.lean)
zeigt für feste Quellen und eine lineare Antwort, wie ein Kontakt das
Auswahlsignal eines zweiten um die gemeinsame Kovarianz mal Änderung
des Betrags verringert. Bei nur einem veränderlichen Kontakt mit Rate
0,003 behält ein identisches Signal nach 16 Aktualisierungen mindestens
95,2 % seines Ausgangswerts. Mehrere gleichzeitig veränderte Gewichte,
Rückkopplung und nichtlineare Antworten sind im realen Graphen aktiv.
Die Schranke ist deshalb keine Vorhersage seiner Leistung.

## Gegenprobe und Grenzen

Aus 40 gespeicherten Graphen ziehen wir 40.960 Sätze frei, jeweils
128 je Startwort. 39.497 beginnen mit einem Modalverb, 39.272 setzen
auch das richtige Verb und **39.271 (95,88 %)** zusätzlich den
Punkt. Das erste Modell mit Start 15726 und Zuordnung 0 erzeugt auf
CPU und CUDA alle acht gleichen Fortsetzungen, darunter „Hunde sollen
bellen.“ und „Frösche sollen quaken.“

Die Aufgabe umfasst genau ein kurzes Satzmuster. Eine Zuordnung vom
Tier zum Verb und die Unterscheidung der drei Positionen reichen aus.
Für die Wahl des Verbs ist die Bedeutung des Modalverbs unerheblich.
Die Probe sagt wenig über die Fähigkeit aus, zwei unabhängige Hinweise
zwingend miteinander zu verrechnen.

## Aufwand und Reproduktion

[Messdaten und Prüfsummen](direct-local-spacing). 480 Entwicklungsprozesse
mit 1.178,03 CPU-Sekunden und 20.644 KiB maximalem RSS je Prozess.
320 Bestätigungsprozesse mit 895,22 CPU-Sekunden und 57.464 KiB.
Wiederholung, Speicherung und Ziehen benötigen 97,45 und 12,81
CPU-Sekunden bei jeweils maximal 92.468 KiB. Der Start aus dem
Python-Prozess kann den RSS-Höchststand beeinflussen. Größe der
Inferenzdateien 272.117 bis 274.622 Bytes.

~~~sh
python3 -B docs/benchmarks/tools/direct_local_spacing.py
python3 -B docs/benchmarks/tools/direct_local_draws.py --spacing
cargo build --release --locked --example neural_signal --features checkpoint
exe=target/release/examples/neural_signal
"$exe" --local-pairing transfer spacing 15726 0 4 1 0.5 save /tmp/local-15726.nvt
"$exe" --complete /tmp/local-15726.nvt 'Hunde' 3
"$exe" --complete /tmp/local-15726.nvt 'Frösche' 3 0.09375 1 16002
python3 -B docs/benchmarks/tools/direct_local_spacing.py --collect /tmp/new-spacing
python3 -B docs/benchmarks/tools/direct_local_draws.py --spacing --root /tmp/new-spacing --save
~~~
