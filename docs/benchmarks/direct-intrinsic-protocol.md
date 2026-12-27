# Lernen die Eigenschaften einzelner Zellen schnell genug?

Die [beinahe additiven Ausgaben](direct-interaction.md) lassen offen,
ob das Training die vorhandenen Nichtlinearitäten ausschöpft. Beim
direkten Buchmodell optimiert AdamW die Synapsen. Der individuelle
Bias der Zellen und der gemeinsame rekurrente Faktor erhalten bisher
jeweils einen einfachen Gradientenschritt. Beim Übergang von einem
gemeinsamen zu einzelnen Faktoren entfällt die Summe der Zellgradienten.
Die gleiche Lernrate kann dadurch eine andere effektive Schrittweite
haben.

Wir testen den Einfluss der Optimierung an den **bereits vorhandenen**
Zellparametern. Als Zustand einer Zelle gilt vor Anwendung des tanh die
Summe aus synaptischem Strom, äußeren Reizen, Bias und dem mit einem
rekurrenten Faktor multiplizierten letzten Zellausgang. Der Faktor darf
negativ werden. Alle Verbindungen unterliegen weiter der Polarität
ihres Quellneurons und der Gewichtsgrenze pro Ziel. Es gibt keine neue
Projektionsmatrix und keinen weiteren Speicher für die Generierung.

## Vergleich

526 Neuronen, 32.000 Synapsen, vier Schritte, Temperatur 0,02 und
einfacher Eingangsreiz entsprechen der ursprünglichen Referenz.
Der [Versuch zur Reizstärke](direct-drive-protocol.md) verändert diese
Grundeinstellung hier nicht. Wir verwenden die gleichen 16.384
verschiedenen Blöcke in gemischter Reihenfolge. In allen zwölf Läufen
ergeben vier Blöcke pro Update 4.096 Updates mit 360.448 Zielen.
Die gleiche Phasenfolge reduziert die Grundlernrate zweimal. Neue
Synapsen und Zellen sind für diese Messung deaktiviert.

| Gruppe | Start des rekurrenten Faktors | Zellbias | Rekurrenter Faktor |
|---|---|---|---|
| shared | gemeinsam 0,3 | SGD oder AdamW × 0,1 oder × 1 | gemeinsamer SGD-Schritt |
| local | einzeln 0,3 | SGD oder AdamW × 0,1 oder × 1 | SGD oder AdamW × 0,1 oder × 1 |

Das vollständige Kreuz der zweiten Zeile hat neun Bedingungen. Alle
Zellbiaswerte beginnen bei null. AdamW erhält dieselben Koeffizienten
wie bei den Synapsen, β₁ = 0,9, β₂ = 0,999, ε = 10⁻⁸, ohne Gewichtszerfall.
Die Faktoren beziehen sich auf die phasenabhängige Grundlernrate
0,008, 0,004 oder 0,0016. Die bestehende Begrenzung der Zellgradienten
bleibt aktiv. Die Zusatzkosten von AdamW betreffen nur das Training.
Die Auswahl verwendet CPU-Läufe mit Start 14831.

## Auswertung

Für die gemeinsame Validierung auf pg12, pg45 und pg36 messen wir
mittlere NLL, Treffer im Gesamtvokabular und die Veränderung der
Zellparameter für Eingänge, innere Zellen und Ausgänge getrennt. Wir
protokollieren Laufzeit, maximalen Prozessspeicher, Anzahl und Größe
der gespeicherten Zustände. Die besten Werte für gemeinsames und
individuelles Gedächtnis werden gegen die ursprüngliche Referenz
(shared mit SGD) verglichen. Wir wählen die Alternative mit der
kleinsten NLL, dann mehr Treffern, dann weniger zusätzlichen
Optimierungszuständen und schließlich in Tabellenreihenfolge,
wobei der Bias der erste Index ist. Fehlgeschlagene Läufe bleiben
dokumentiert und sind von der Auswahl ausgeschlossen.

Ab 0,02 Nats mittlerem Vorteil wiederholen wir Referenz und Gewinner
auf 14832, 14833 und 14834. Für eine Bestätigung muss der Gewinn in
jedem Graphen positiv und im Mittel erneut mindestens 0,02 Nats sein.
Wir vergleichen zusätzlich die gekreuzten Kontexte für die beste
Alternative und die Referenz. Eine größere Interaktion allein ist
kein Erfolgskriterium. Sämtliche Messungen dieser Studie verwenden
nur die Validierung. Die Beurteilung anhand neuer Bücher erfolgt
erst nach Wahl der Trainingsstrategie.
