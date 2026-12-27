# H95 · Wie weit reicht der Fehler eines einzelnen Verbs?

Wir verwenden die H94-Netze mit 1.000 Zellen, 16.000 Kanten und Seeds
13401–13403. Vor und nach 128 regulären Fast-Updates mit je vier
Geschichten messen wir nur die Kreuzentropie des Tierverbs. Der
[H94-Trainingslauf](h94-training-protocol.md) dient als Vergleich für
die Reihenfolge und die Verluste der Updates. Die Diagnose verändert
weder Gewichte noch Optimierer.

Die H94-Testgeschichten 56–63 enthalten alle acht Tiere einmal. Das Tier
steht an Index 10. Wir präsentieren den sechsteiligen Mittelsatz nullmal,
einmal (Original), viermal oder sechzehnmal. Zwischen Tier und Verb
stehen dadurch 2, 8, 26 oder 98 Wörter bzw. Satzzeichen. Das richtige
Präfix läuft mit vier Ticks je Eingabe bis unmittelbar vor das Verb.
Die Längen außerhalb des Originals sind gezielte Störungen. Die
Wiederholungen verändern neben der Distanz auch den Eingabestrom.

Primär messen wir die L2-Norm des Gradienten nach der Einbettung des
genau einmal präsentierten Tiers relativ zur Norm des Aktivitätsgradienten
an der Auslese. Ergänzend erfassen wir nach jedem Eingabetoken vom Tier
bis zur Auslese die L2-Normen der Gradienten nach neuronaler Aktivität und
synaptischer Spur. Wir berichten den Median der einzelnen Verhältnisse
über 24 Fälle je Bedingung sowie die Streuung nach Seed. Die Aktivitäts-
und Spurvektoren haben unterschiedliche Dimensionen und Einheiten.

Der Kontrolllauf setzt die Schreibstärke bei identischen Gewichten auf
null. Er berechnet die gesamte Vorwärtsbahn neu. Der Vergleich erfasst
damit auch Änderungen der Zustände und Freigaben. Der Spurgradient kann
bei deaktivierter Schreibung ungleich null sein, weil eine hypothetische
Änderung der Spur bei der Übertragung weiterhin wirken würde.

## Zusatzkontrolle nach der ersten Messung

Bei 98 Zwischentokens treten große Gradienten auf. Um den Einfluss des
wiederholten Satzes einzugrenzen, ersetzen wir die ersten 15 seiner
16 Vorkommen durch die 15 übrigen Mittelsätze in der Reihenfolge des
ersten Auftretens in Validierung, Test und Trainingssplit. Das Ende bleibt
identisch. Die gemischten Fälle tragen den Zusatz `Mixed`. Die Kontrolle
ändert zugleich Satzinhalt und Reihenfolge, bei fester Länge.
