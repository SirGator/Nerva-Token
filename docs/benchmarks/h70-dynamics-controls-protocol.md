# H70-I · Zusatzkontrollen für die Stärken der Mechanismen

Diese explorative Diagnose entstand nach der Auswahl und Validierung.
Die Hauptkriterien und ihre Parameter bleiben unverändert. Wir
verwenden nur die Validierungsinitialisierungen 1751 bis 1756.

## Hemmung und Rezeptor bei passenden Stärken

Die Suche wählte H mit (0,125, 0,875, 0, 0). D allein erzielte bereits
mit Stärke 0,5 eine günstige mittlere NLL. Wir entfernen C und D
jeweils einzeln aus H. Mit diesen Einzelarmen prüfen wir, welchen
Beitrag die beiden Mechanismen bei den tatsächlich ausgewählten
Stärken leisten. Ein neuer Kopf wird für jede Variante angepasst.

## Schwelle der Konkurrenz

Bei F = 0,5 stieg die NLL deutlich. Im kleinen Generationstest
verschwanden bei starker Konkurrenz nach dem Reset alle Logits des
ersten Schritts. Die Schwelle F q hängt von Aktivitätsbeträgen ab,
während die rekurrente Summe bereits durch Gewichte, Routing und
Vorzeichenausgleich verkleinert sein kann.

Wir messen die Konkurrenz einzeln bei F = 0, 1/1024, 1/256, 1/64,
1/16, 1/8, 1/4 und 1/2. Neben der mittleren Validierungs-NLL wie
im Hauptversuch erfassen wir die Wirkung der gespeicherten Spur auf
die neuronale Antwort vor der Änderung. Dazu verwenden wir die zwölf
Validierungsbelegungen in je vier Rotationen, 64 Fülltokens, denselben
Schlussmarker und alle vier Anfragen ab Ruhe. Das ergibt 192 Antworten
pro Initialisierung und Variante. Wir vergleichen jede mit derselben
Anfrage nach Löschung der Spur. Wir zählen identische Ausgabevektoren
in FP32 und berechnen die Wurzel des mittleren quadrierten Unterschieds
über alle 128 Neuronen und alle Antworten. Dieser Wert beschreibt die
Signaländerung und ist kein eigenes Maß für Erinnerungsqualität.

OpenRead, H und F bei 0,5 müssen die NLL der Hauptvalidierung exakt
reproduzieren. Wir wählen keine neue Regel anhand dieser Diagnose aus.
