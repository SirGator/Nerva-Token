# Signalstärke und Lernrate auf Prosa

Nach der Kalibrierungsdiagnose variieren wir nun die Temperatur
**während des Trainings**. Eine positive Änderung verschiebt im
bereits trainierten Modell die Rangfolge der Tokens nicht. Beim
gemeinsamen Lernen ändert sich jedoch auch das Fehlersignal an den
Ausgabeneuronen und auf den vorgelagerten Pfaden.

Wir verwenden 2.048 verschiedene Trainingsblöcke, die regionale
Verdrahtung broad mit 1.000 Zellen, 16.000 Synapsen, Zellbias,
gemeinsam gelernter Rückkopplung, festen Ports und 1.024 Updates
wie im [Datenvergleich](direct-data.md). Der erste Suchlauf hat
Seed 13801 und nutzt das Validierungsbuch.

| Größe | Werte |
|---|---|
| Startfaktor der Gewichte | 2, 3, 4 |
| Temperatur | 0,01, 0,02, 0,04 |
| Lernrate | 0,001, 0,002, 0,004, 0,008 |

Wir wählen unter allen 36 Kombinationen die niedrigste NLL nach
1.024 Updates. Zur Bestätigung vergleichen wir sie mit der alten
Kombination 3 / 0,02 / 0,004 unter den Starts 13802 bis 13804.
Bei identischer Wahl wiederholen wir nur diese Einstellung.
Wir verwenden die nächsten 512 Passagen im Testbuch ab Index 832
und die zugehörigen Häufigkeitskontrollen. Eine Verbesserung soll
im Mittel mindestens 0,02 Nats pro Token betragen und in jedem
Start das gleiche Vorzeichen haben. Ein Vergleich mit dem Bigramm
erfolgt auf demselben Text mit derselben BPE-Zerlegung. Die
Suchkosten werden getrennt vom Aufwand eines Modells ausgewiesen.
