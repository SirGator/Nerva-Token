# Wie viele Vorgänger nutzt das direkte Netz auf Buchtext?

Die [Bücherstudie](direct-library.md) erreicht einen geringeren Verlust
als ein Bigramm und einen höheren als ein Viergramm. Wir wollen messen,
wie viel von dieser Lücke mit der Verarbeitung der letzten zwei oder
drei Eingaben zusammenhängt.

## Eingriff

Wir verwenden die drei gespeicherten interleaved-Graphen 14804 bis
14806 mit ihrer eigenen Tokenisierung. Jede Zahl bezieht sich auf die
drei Validierungsbücher pg12, pg45 und pg36, jeweils 256 Blöcke mit
22 Zielen. Trainingsdaten und Testbücher bleiben unverändert.
Während eines Blocks gibt es keinen Reset.

Bei jeder Position 12 bis 22 eines Blocks bleibt das Ziel gleich.
Die k unmittelbar vorangehenden Eingaben bleiben an derselben Stelle,
alle weiter zurückliegenden Eingaben kommen von einem anderen Block
desselben Buchs. Für Block i wählen wir (i + 127) modulo 256.
Damit sehen alle Kontexte gleich viele Eingaben seit dem Start.
Die Häufigkeit jedes Tokens bleibt für jede Position gleich. Wir
verwenden alle k von 0 bis 11 sowie den unveränderten Originalkontext.
Alle 8.448 Ziele pro Modell kommen bei jeder Länge genau einmal vor.

Wir führen die identische Veränderung auch mit den geglätteten
Häufigkeiten der Ordnungen eins bis vier aus dem gleichen Training
durch. Ab k = Ordnung − 1 müssen alle Ausgaben der jeweiligen
Häufigkeitsreferenz unverändert bleiben. Die unbearbeiteten Vorhersagen
der neuronalen Modelle auf allen 22 Zielen müssen pro Buch mit den
früheren CPU-Messungen übereinstimmen. Wir verlangen identische
Trefferzahlen und höchstens 0,00001 Nats Unterschied im Mittel.

## Auswertung

Für jeden Abschnitt zählen wir Treffer, geänderte erste Plätze, den
mittleren Mehrverlust gegenüber den unveränderten Eingaben und die
mittlere KL-Divergenz von der ursprünglichen zur veränderten Verteilung.
Die Differenz zwischen k−1 und k ist der Gewinn, wenn wir den k-ten
Vorgänger wiederherstellen. Der Gewinn kann auch negativ sein.
Wir berichten die Werte getrennt nach Graph und Buch und dann gemittelt.

Für die erste Diagnose gilt der frühere Kontext über die letzten
drei Tokens hinaus als praktisch nützlich, wenn k = 3 bei jedem
Graphen im Mittel mindestens 0,02 Nats schlechter abschneidet als
die vollständige Vorgeschichte. Als zweite Kennzahl bestimmen wir
das kleinste k, ab dem jede verbleibende Messung des Graphen im
Mittel höchstens 0,01 Nats vom Original abweicht.

Eine künstliche Nahtstelle kann ebenfalls die Vorhersage erschweren.
Die Werte messen deshalb die Wirkung dieses konkreten Eingriffs.
Sie sind weder eine Obergrenze für die Gedächtniskapazität noch eine
Messung freien Erzählens. Die Diagnose wählt keine neuen Testdaten aus.
