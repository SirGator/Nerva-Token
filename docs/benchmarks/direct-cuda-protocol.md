# Kontrolle der GPU-Ausführung über 1.024 Updates

Die neue GPU-Ausführung übernimmt Zellübergänge, Übertragung,
Schreibentscheidungen, Spuren und Rückwärtsrechnung aus dem
[gemeinsamen Framework](https://github.com/SirGator/NERVA/blob/main/docs/research/cuda-activity.md).
Das Tokenmodell behält das Lernziel, die drei Lernratenstufen,
den Optimierer, die Portzuordnungen und die bisherige CPU-Auswertung.
Die feste Topologie erlaubt es, Rechenwege bei gleichem Anfangsgraphen
zu vergleichen.

Wir verwenden 1.024 [Geschichten](direct-data.md) oder 2.048
[Buchpassagen](direct-book.md) und jeweils vier Beispiele mit 22
Zielen pro Update. Die Validierung enthält 64 Folgen pro Korpus.
Die Startwerte sind 14401, 14402 und 14403. Wir verwenden die dort
beschriebenen Einstellungen für den regionalen Graphen broad mit
1.000 Zellen, 16.000 Synapsen, Zellbias und Lernrate 0,008.
Beide Ausführungen starten beim gleichen Initialzustand und erhalten
dieselben Mini-Batches.

Wir messen die NLL und Token-Treffer nach 0, 256, 512 und 1.024 Updates
sowie die Zahl vollständiger gültiger Geschichtenpaare im freien Lauf.
Die mittlere Differenz der abschließenden NLL je Aufgabe sollte im
Betrag höchstens 0,01 Nats betragen, der Verlust höchstens drei
von 96 freien Paaren. Dies sind praktische Prüfschwellen für einen
kleinen Pilotversuch. Punktweise Unterschiede, einschließlich
abweichender Entscheidungen, werden getrennt berichtet. Drei
Starts erlauben keinen statistischen Äquivalenznachweis.

Die Durchläufe werden je Backend und Korpus nacheinander ausgeführt,
mit wechselnder Reihenfolge CPU und CUDA. Die reine Trainingszeit
umfasst Vorwärts- und Rückwärtslauf sowie den Optimierer. Die gesamte
Prozesslaufzeit schließt Initialisierung, CUDA-Kompilation und
Validierung ein. Beide Werte hängen von der weiteren Rechnerlast ab.
Die maximale residente Prozessgröße (RSS) misst nur den Hauptspeicher.
