# Wie oft lohnt sich dieselbe Prosa?

Die [Datenstudie](direct-library.md) hat die über acht Bücher verteilte
Reihenfolge interleaved ausgewählt. Ein Viergramm erreicht auf der
Validierung rund 0,48 Nats weniger Verlust als das direkte Netz.
Wir prüfen jetzt, welche Fortschritte mehr Training mit genau diesen
16.384 Blöcken und verschiedenen Batchgrößen ermöglicht.

## Konstante Bedingungen

Training und Validierung übernehmen die
[bisherige Aufteilung und Normalisierung](direct-library-protocol.md).
Die Netzgröße bleibt bei 526 Zellen, davon 135 Rezeptoren und 135
Ausgabeneuronen, mit 32.000 Synapsen und Rückkopplung nach Profil loop.
Wir behalten vier Schritte je Eingabe, lokale synaptische Spuren,
Zellbiaswerte und eine Ausgabetemperatur von 0,02 bei. In diesem Versuch
bleibt die Topologie fest. Alle Gewichte der Signalwege liegen im Netz.

Jeder Durchgang zeigt dieselben 16.384 Blöcke einmal. Wir verwenden die
Datenstarts 94100, 94101 und so weiter, mit je einer neuen Mischung
innerhalb der Bücher und je acht aufeinanderfolgenden Blöcken aus
acht verschiedenen Quellen. Alle Bedingungen nutzen denselben Anfang
der Datenfolge. Auch das erste Viertel und die Hälfte der längeren
Läufe sind vollständige Durchgänge.

## Auswahl

Wir kreuzen 1, 4 und 12 Durchgänge mit 4 und 16 Blöcken je Update.
Die Starts 14811, 14812 und 14813 gelten für alle sechs Bedingungen.
Pro Durchgang verarbeiten wir 360.448 Ziele. Das sind 4.096 oder
1.024 Updates. Bei gleichem Datenbudget ändern sich mit der Batchgröße
auch die Zahl der Gewichtsanpassungen und die Mittelung der Gradienten.

Die Lernraten sind 0,008 in der Entwicklung, 0,004 in der Stabilisierung
und 0,0016 im Fine-Tuning. Nach einem Viertel und der Hälfte des gesamten
Laufs wechseln wir die Phase. Wir erfassen die NLL und Top-1-Treffer
auf allen drei Validierungsbüchern zu Beginn, vor den Phasenwechseln
und nach jedem Durchgang. Die GPU verarbeitet Training und Bewertung.
Die Auswertung verändert den Graphen nicht.

Es zählt ausschließlich die letzte mittlere Validierungs-NLL über die
neun Kombinationen aus Buch und Start. Bei Gleichstand wählen wir zuerst
weniger Durchgänge, danach den kleineren Batch. Wir berichten zusätzlich
den Verlustgewinn je 100.000 verarbeiteter Ziele, je Trainingsminute,
die Speichermessungen und die Zwischenwerte. Die Laufzeiten hängen von
der gleichzeitigen Nutzung des Rechners ab.

## Unabhängige Prüfung

Nach der Auswahl wiederholen wir den Gewinner und die Referenz mit einem
Durchgang und vier Blöcken pro Update auf den Starts 14814 bis 14816.
Bei identischen Einstellungen genügt ein Lauf pro Start. Wir prüfen die
ersten je 512 Blöcke der für diese direkte Modellreihe zurückgehaltenen
Bücher pg174, pg2701, pg1400 und pg1184
([Prüfsummen](direct-passes.sha256)). Bei einer Kollision mit den
dekodierten Trainings- oder Bewertungsblöcken bricht die Messung ab.

Ein Fortschritt erfordert eine geringere mittlere NLL bei jedem Start
und mindestens 0,02 Nats Gewinn im Mittel. Die Regel gilt separat für
die bisherige neuronale Referenz und die Häufigkeitsmodelle bis Ordnung
zwei, drei und vier. Sie sehen dieselben verschiedenen Trainingsblöcke
je einmal mit der unveränderten Glättung. Mehrfache Durchgänge verbrauchen
zusätzliche Rechenzeit und Trainingsziele. Wir untersuchen die Qualität
bei festem Textbestand. Auch bei gleicher NLL wäre damit noch kein
Effizienzvorteil nachgewiesen. Das Abschalten neuer synaptischer Spuren
bei der Prüfung dient der Diagnose. Alle Messungen beziehen sich auf das
nächste Token bei gegebenem Präfix in Blöcken von 23 Tokens.
