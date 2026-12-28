# Zeit für die Anpassung bereits gebildeter Verbindungen

Im [letzten Farblauf](direct-local-release.md) können nach 61 der
1.024 Durchgänge bereits alle 16 Plätze belegt sein. Eine gerade
entstandene Verbindung kann die lokale Abweichung bis zur nächsten
Bildung nur über wenige kleine Gewichtsschritte verändern. Eine
[formale Abschätzung](https://github.com/SirGator/NERVA_Math/blob/main/src/NERVA/Development/LocalResidual.lean)
behandelt dazu den Sonderfall einer linearen, unveränderten Quelle.

Wir lassen die Zahl der Präsentationen, die Graphen, 16 Plätze je
Empfänger, Rate 0,003, Skalen 0,5 und die übertragene Quelle u gleich.
Bei jedem Durchgang werden die vorhandenen Beträge und die Grundströme
angepasst. Lediglich der zeitliche Abstand möglicher neuer Kontakte
ändert sich. Die erste Gelegenheit bleibt beim ersten Durchgang.

* Hauptvergleich auf 15822 bis 15841 mit beiden Zuordnungen. Alle
  32 Durchgänge eine Gelegenheit gegenüber bisher vier. Zusätzlich
  16 und 48 als Verlaufskontrollen. Alle enden nach 1.024 Durchgängen.
* Bei 32 wieder alle Eingriffe aus dem
  [ursprünglichen Protokoll](direct-local-switch-protocol.md).
  Für einen passiven Vergleich nach 256 und 512 Durchgängen speichern
  wir die Ausgaben auf einer getrennten Kopie aller vier Zeitpläne.
  Die Messungen beeinflussen den weiteren Verlauf nicht.
* Hauptziel mindestens 16 von 20 vollständig gelöste Graphen und
  mindestens zwölf mehr als Zufall. Spezifische I-Quellen wie bisher
  mindestens 0,03 Wahrscheinlichkeitsgewinn auf der ganzen Folge und
  14 Siege. Einen Vorteil durch längere Zwischenzeit verlangen wir
  ab mindestens vier zusätzlichen vollständig gelösten Graphen und
  mindestens acht zusätzlichen richtigen Folgen bei Abstand 32
  gegenüber vier. Jeder Rückgang wird ebenfalls berichtet.
* Welche Kontakte entstanden sind, protokollieren wir pro Empfänger
  für alle vier Zeitpläne. Insbesondere prüfen wir den Überlapp der
  tatsächlich wirksamen Quellen für beide Farbzellen und die Zahl der
  auf null begrenzten Gewichte. Die Analyse ist beschreibend.
