# Behalten Zellen die Zuordnung zwischen Tier und Ort?

Bei [drei Schritten](direct-binding-period.md) erzeugt der Graph beim
ersten Verb in allen 192 Fällen einen der beiden genannten Tierlaute.
In 94 Fällen wählt er den falschen Ort. Wir prüfen, ob eine lernbare
Eigenrekurrenz der einzelnen Zellen oder mehr kurze Verbindungen die
Abhängigkeit zwischen dem Ort der Vorstellung und der Nachfrage
verstärken. Es gibt keine nachträgliche Auswahl unter den Tieren.
Alle 109 Ausgabeneuronen bleiben im Wettbewerb.

## Eingriffe

Wir übernehmen die 3.072 Updates, 344.064 Ziele, drei Schritte pro
Token, Start 14701 und die Folge kurz vor lang unverändert. Wir
verwenden die CPU und vergleichen folgende Startwerte des
Koeffizienten der eigenen letzten Aktivität vor dem tanh.

| Name | Eingang | Kern | Ausgang | Lernbar |
|---|---:|---:|---:|---|
| shared | 0,30 | 0,30 | 0,30 | ein gemeinsamer Wert |
| local | 0,30 | 0,30 | 0,30 | je Zelle |
| input | 0,85 | 0,30 | 0,30 | je Zelle |
| core | 0,30 | 0,75 | 0,30 | je Zelle |
| spread | 0,30 | 0,30 bis 0,90 | 0,30 | je Zelle |

Die heterogenen Werte im Kern sind aus dem Start und der Zellnummer
gezogen, unabhängig von den Tokenbezeichnungen. Die vier zusätzlichen
Läufe verwenden dieselben 1.000 Zellen und 16.000 Verbindungen wie die
bereits vorliegende Referenz. Gleiche Anfangswerte bei local und shared
müssen die gleichen Anfangsverluste ergeben. Zuschreibungen zum Antrieb
oder zur Gedächtnisdauer bedürfen weiterer Eingriffe, da die Koeffizienten
auch die Sättigung beeinflussen.

Wir vergleichen daneben mit shared und spread bei 474 Zellen und
16.000 oder 32.000 Synapsen sowie bei 1.000 Zellen und 32.000 Synapsen.
474 lässt bei je 109 Eingabe- und Ausgabezellen noch 256 Kernzellen.
Wir skalieren wie im [Rückkopplungsversuch](direct-balance-protocol.md)
die rekurrenten Projektionen, hier mit r = Kernzellen / (782 k) und
k = Synapsenzahl / 16.000. Die Basisamplituden sind innerhalb der
Projektionen vergleichbar. Die Zahl der Pfade und der Rechenaufwand
dürfen sich ändern.

## Prüfung

Die Auswahl verwendet zuerst die 96 Paare vollständig richtiger
freier Fortsetzungen der Validierung unter vertauschter Nachfrage,
dann die Zahl der einzelnen Fortsetzungen und schließlich die
Verb-NLL. Als zusätzliche Diagnose zählen wir, bei wie vielen
Nachfragepaaren sich das erste Verb überhaupt ändert und bei wie
vielen es in beiden Richtungen richtig ist. Das grenzt die Wirkung
des Ortsworts vom Behalten beider Tiernamen ab. Für die Replikation
gelten weiter mindestens 68 vollständige Paare. Wir behalten die
Testpaare bis dahin zurück.

[Ergebnisse der Zeitkonstanten und Kontaktzahlen](direct-binding-dynamics.md)
