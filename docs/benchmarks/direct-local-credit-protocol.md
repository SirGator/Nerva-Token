# Beschleunigen lokal entwickelte Pfade das spätere Lernen?

Bei der [Prüfung mit zwei Sätzen pro Verlauf](direct-local-starts.md)
verdeckte der stärkste Ausgang Unterschiede in der Verteilung. Jetzt
zählt primär die Masse gültiger vollständiger Sätze aus Ruhe unter
der nativen Temperatur 0,125. Weder Modalauswahl noch Verb oder Punkt
erhalten im Betrieb eine Einschränkung.

## Aufbau und Eingriffe

20 neue Grundgraphen 16390 bis 16409 mit den beiden bisherigen
Verbzuordnungen. 256 Zellen, 21 Wörter, drei Schritte pro Wort, steiles
Profil, Gruppen von zwei Sätzen, einfache Zielgewichte. Bis einschließlich
Epoche 256 bleibt das [bisherige Training](direct-local-joint.md)
unverändert. Danach weitere 256 Epochen mit der gleichen niedrigen
Lernrate und unveränderter Topologie.

Vier Lernläufe kreuzen die lokale und zufällige Quellwahl mit
Mitnahme oder Rücksetzung der neuen Gewichte und erlernten Grundströme
nach 64 Epochen. Die zufällige Wahl übernimmt nur Empfänger,
Vorzeichen und Entstehungszeitpunkt vom lokalen Modell. Ein fünfter
Lernlauf nimmt das lokal ausgebildete Modell und vertauscht vor dem
gemeinsamen Training nur die hemmenden Quellen über eine feste
Permutationsschleife wie in der [Übertragungsstudie](direct-local-transfer.md).
Keine weitere Änderung der Polaritäten oder der Kontaktstärken.
Ein zusätzlicher Eingriff sperrt die neuen hemmenden Kontakte nur
während der Auswertung des vollständigen lokalen Modells.

## Messungen

Nach 64, 80, 96, 128, 160, 192, 224, 256, 384 und 512 Epochen wird
auf eingefrorenen Kopien jede zulässige Fortsetzung für alle acht
Tiere exakt ausgewertet. Bekanntes und ausgelassenes Modalverb
bleiben getrennt auswertbar. Die Wahrscheinlichkeit gilt je Tier
gleich gewichtet, die zwei Verbzuordnungen pro Grundgraph werden
gemeinsam bewertet.

* Bestätigung bei Epoche 256 mit mindestens zehn Prozentpunkten mehr
  gültiger Masse gegenüber Zufallsquellen und zwei Punkten gegenüber
  der Sperre der neuen I. Jeweils Vorteil auf mindestens 14 Graphen.
* Eigener Strukturbeitrag bei null gesetzten neuen Parametern ab
  fünf Prozentpunkten und 14 positiven Graphen bei Epoche 256.
* Beitrag der konkreten hemmenden Quellen über die gemeinsame
  Ausbildung hinweg ab zwei Prozentpunkten und 14 positiven Graphen
  gegenüber ihrer Vertauschung bei Epoche 256.
* Dateneffizienz gemessen bis zum ersten Messpunkt mit mindestens
  50 % gültiger Masse je Graph. Ein Vorsprung erfordert mindestens
  eine Messstufe weniger auf 14 Grundgraphen gegenüber dem zufällig
  gewachsenen Modell mit Mitnahme. Wir zählen auch die 64 Epochen
  lokaler Entwicklung. Wo beide die Grenze bis 512 verfehlen,
  entsteht kein Vorteil.
* Verlängerung als eigene Prüfung. Erreicht das unveränderte Verfahren
  mindestens 80 % gültige Masse bei Epoche 512, während mindestens
  95 % der Einzelstarts und vorgegebenen Paare bei maximaler Aktivität
  richtig bleiben? Verbleibende Unterschiede der Bedingungen,
  Phasenverlauf und Zusammenspiel der Faktoren werden ausgewiesen.
