# Wie oft sollte das Netz einen Satz beginnen?

Beim [gemeinsamen Training](direct-local-joint.md) erzeugte das Netz
aus Ruhe unter 320 Tiernamen 61 Mal das richtige Tierverb zu früh und
zweimal den Punkt. Auf vorherige Sätze kann es sich dort nicht stützen.
Wir halten das lokale Lernen, die direkten Ports, die Lerndauer, das
steile Profil und die Grundlernrate 0,004 fest.

## Zwei Faktoren nach der lokalen Entwicklung

* Wir gruppieren die 24 Sätze pro Epoche in Folgen von einem, zwei
  oder vier Sätzen. Damit wird dasselbe Netz beim nachfolgenden
  Sprachtraining 24, zwölf oder sechs Mal pro Epoche aus Ruhe gestartet.
* Der erste zu lernende Übergang **jedes Verlaufs** erhält Gewicht
  eins, zwei oder vier. Alle weiteren Ziele behalten Gewicht eins.
  Die Gewichtung kennt nur die Startposition. Der Nenner des
  Sprachverlusts ist die Summe der Gewichte. Zwischen den Sätzen
  bleibt der Übergang zum jeweils nächsten vorgegebenen Tier wie
  bisher ohne Lernziel. Diese Änderung gilt für beide Lernphasen
  nach dem Wachstum. Die Generierung bleibt unverändert.

16364 bis 16369 mit beiden Verbzuordnungen und nur geübten
Wortpaaren zur Auswahl. Wie zuvor entscheidet bei Epoche 256 die
kleinste der vier Erfolgsquoten, dann ihr Mittel und die Zahl der
vollständig erfolgreichen Grundgraphen. Bei Gleichstand zunächst
kleineres Gewicht, dann längere Gruppe.

## Prüfung und Unsicherheit

Auf 16370 bis 16389 prüfen wir die gewählte Variante, die bisherige
Referenz mit vier Sätzen und einfachem Gewicht sowie beide
zugehörigen Änderungen jeweils für sich. Je 20 neue Grundgraphen
mit zwei Verbzuordnungen und ausgeschlossenen Kombinationen.
Ziel mindestens 95 % pro Hauptaufgabe sowie 32 zusätzliche freie
Starts ab Ruhe, mehr davon auf mindestens 14 Grundgraphen und kein
Verlust über zwei Prozentpunkte auf einer der drei anderen Aufgaben
gegen die Referenz. Den Beitrag der einzelnen Faktoren berichten wir
auch bei fehlender Verbesserung.

Wir prüfen beim gewählten Modell wieder die Sperre der neuen
erregenden und hemmenden Kontakte und das Aussetzen des schnellen
Schreibens. Außerdem prüfen wir eine vollständige Ausbildung mit
zufällig gewählten Quellen bei gleicher Polarität, Bildungsepoche und
Empfänger. Für einen Beitrag der Quellwahl oder Polarität gelten
weiterhin 512 zusätzlich gelöste Folgen über beide Ströme und ein
positiver Unterschied auf mindestens 14 Graphen. Zusätzlich zeigen
wir die Lernverluste je Zielposition und prüfen die Verteilung der
Fortsetzungen aus Ruhe über alle 21 Ausgänge. Die vier erlaubten
Modalverben werden bei dieser Wahrscheinlichkeitsrechnung über
sämtliche zulässigen Fortsetzungen summiert. Eine geringe Fehlerrate
bei Wahl des stärksten Ausgangs erlaubt noch keinen Schluss auf die
Qualität gezogener Wörter.
