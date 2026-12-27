# Wie beeinflussen Zahl und Dichte der Verbindungen die Sprachvorhersage?

[H103](h103.md) verändert bei gleicher Gesamtgröße die Verteilung der
Synapsen über die Regionen. Hier variieren wir die Zahl der inneren
Zellen und die Kontaktzahl getrennt. Weniger innere Zellen könnten
mehr kurze Signalwege zwischen Eingabe und Ausgabe bereitstellen,
zugleich aber die Überlagerung verschiedener Reize erhöhen.

## Vergleich vor dem neuen Test

Alle Modelle behalten je 135 feste Ein- und Ausgabezellen. Der Faktor
k beträgt 1 oder 2. Die Synapsenzahlen sind 5.400 k von der Eingabe ins
Innere, 3.040 k innerhalb des Kerns, 5.400 k vom Kern zur Ausgabe und
2.160 k von der Ausgabe in den Kern. Zu jedem Budget vergleichen wir
256, 730 und 1.460 innere Neuronen. Das ergibt 526, 1.000 oder 1.730
Zellen und insgesamt 16.000 oder 32.000 Synapsen. Pro fünfter innerer
Zelle gibt es ein hemmendes Neuron. Das Startintervall der einzelnen
Gewichte bleibt gleich. Da die Initialisierung im Framework mit
N / E skaliert, wählen wir den Vorfaktor 3 × 1.000 × k / N. Die
Gesamteingangsstärke und die daraus folgenden Eingangsbudgets dürfen
sich mit der Verdrahtung ändern.

Wir verwenden 2.048 Blöcke von pg11, dieselbe BPE und Datenreihenfolge,
denselben direkten Kopf mit Temperatur 0,02 und Zellbias. Der
[gewählte Lernplan](direct-duration-protocol.md) sieht 4.096 Updates
mit 0,008, 0,004 und 0,0016 bei Wechseln nach 1.024 und 2.048 vor.
Jeder Lauf verarbeitet 360.448 Ziele. Alle Varianten verwenden die
GPU für die neuronalen Trainingsfolgen und die CPU für die Validierung.

Die Auswahl minimiert die mittlere NLL auf den ersten 256 Blöcken
von pg12 nach 4.096 Updates über die Starts 14601 bis 14603.
Bei Gleichstand wählen wir zuerst weniger Synapsen und dann weniger
Zellen. Die Zahl der zweistufigen Pfade, der Anteil erreichbarer
Ein-/Ausgabepaare in zwei Schritten und die maximale Zahl eingehender
Synapsen werden vor dem Training aus dem tatsächlichen Graphen
ausgelesen. Zusätzlich vergleichen wir bei jeder Größe die mittleren
Lernkurven und den Rechenaufwand. Die gemeinsame Datenmenge begrenzt
keinesfalls die zusätzlichen Kosten dichterer Graphen.

## Bestätigung

Der gewählte Graph und die Referenz mit 1.000 Zellen und 16.000
Synapsen werden unter 14604, 14605 und 14606 auf denselben Daten
neu trainiert. Bei identischer Auswahl genügt ein Lauf pro Start.
Zur Bestätigung verwenden wir 512 weitere Blöcke von pg55 ab Block
1.856, gezählt ab null. Für einen Vorteil sollen alle drei Starts
die Referenz schlagen und die mittlere NLL um mindestens 0,02 Nats
sinken. Der Vergleich mit dem geglätteten Bigramm verwendet dieselbe
Schwelle getrennt. Wir messen auch Treffer und die Leistung ohne
neue Kurzzeitspuren. Sechs Konfigurationen erlauben keine allgemeine
Aussage über Skalierungsgesetze.
