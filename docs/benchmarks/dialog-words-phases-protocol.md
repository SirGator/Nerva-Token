# Prüfplan für den Zeitpunkt der Stabilisierung

An 20 weiteren Starts 16688 bis 16707 untersuchen wir, wie viel
Leistung die zeitliche Lage der drei Lernphasen bei unveränderten
Beispielen erklärt. In der [längeren Übung](dialog-words-extended-protocol.md)
hatte der Unterschied zwischen B und dem gleich langen Präfix von C
bereits bei 2.448 Updates und denselben Daten 112 zusätzliche
Umkehrungsgruppen ergeben. Dort war am Messpunkt noch kein
Fine-Tuning erfolgt.

Wir halten hier alle drei Phasen ein. Die Struktur bleibt fest, die
gemeinsame Optimierung und das Zellupdate sind aktiv. Entwicklung,
Stabilisierung und Fine-Tuning verwenden die Faktoren 1, 0,5 und 0,2
für die Lernrate. Ein Takt je Zeichen und zwei vor der Antwort.
Die ersten 1.224 Updates üben verschiedene Merkmale, die folgenden
1.224 alle Belegungen. Alle Varianten eines Starts sehen exakt
dieselben 58.752 Beispiele in derselben Reihenfolge mit 24 pro Batch.

Die Enden der Entwicklung (612 oder 1.224) und der Stabilisierung
(1.224, 1.836 oder 2.142) kombinieren wir unter Ausschluss der
leeren Phase. Dazu kommt die Kombination 1.224 und 2.447 mit nur
einem letzten Fine-Tuning-Schritt als Diagnose. Wir führen jede
Variante mit lokaler Schreibstärke 0,65 und mit Stärke null aus.

**Primär** vergleichen wir bei unveränderter Stärke 0,65 die
Phasenenden 1.224 und 1.836 mit dem bisherigen Verlauf 612 und
1.224. Die Änderung soll mindestens 96 zusätzliche vollständige
Umkehrungsgruppen von 240 ergeben, bei mindestens 12 der 20 Starts
helfen und mindestens 2.280 von 2.400 anderen Gruppen lösen. Beide
Fragen und alle vier Belegungen müssen vollständig stimmen. Dieser
Vergleich verändert den zeitlichen Verlauf und die Summe der
Lernraten zugleich.

Ergänzend wiederholen wir mit denselben neuen Starts die längere
Übung über 4.896 Updates bei beiden Schreibstärken. Wir prüfen, ob
der Unterschied zwischen Training mit und ohne Schreiben erneut
auftritt. Für diese Zusatzfrage fordern wir mindestens 24 weitere
Umkehrungsgruppen und mehr Verbesserungen als Verschlechterungen
ohne Schreiben. Der gemeinsame Stand der längeren Läufe nach
Update 2.448 setzt die Übungsfolge XX voraus. Er darf nicht als
Kontrolle zur kürzeren Übungsfolge XU verwendet werden.
