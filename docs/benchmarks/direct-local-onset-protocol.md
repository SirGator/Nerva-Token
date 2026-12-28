# Erste Wörter und fortlaufende Ausgaben unabhängig prüfen

Die [gemischte Prüfung](direct-local-stories.md) erlaubt, dass ein
vorgegebenes Modalverb einen misslungenen vorherigen Satz ausgleicht.
Ein Kontrollbeispiel scheiterte gerade zu Beginn. Wir untersuchen die
Verteilung von Startzuständen bei identischer Wortmenge.

## Ausbildung

Alle Bedingungen übernehmen die lokale Regel aus dem Tierversuch.
Zu Beginn einer Epoche startet der Graph aus Ruhe. Der Gruppenabstand
bestimmt, wie viele Sätze hintereinander ohne Rücksetzung folgen.
Alle sehen pro Epoche genau einmal dieselben 24 Sätze in identischer
gemischter Reihenfolge. Eine Gruppe ist eine Eigenschaft der Darbietung
und wird keinem Neuron übermittelt.

* Gleichbleibende Gruppen aus 1, 4, 8, 12 oder 24 Sätzen.
* Abwechselnd Einzel- und 24er-Gruppen. In einem Zyklus von acht
  Epochen beginnen 1, 2 oder 4 Epochen mit Einzelgruppen, die übrigen
  mit 24er-Gruppen. Wir drehen den Zyklus nach jedem Block um eine
  Stelle, damit Neubildung auch nach anderen Gruppengrößen stattfindet.
* Als zeitliche Gegenproben lernen wir bis zur Epoche 64 mit einzelnen
  Sätzen und danach zusammen oder in umgekehrter Reihenfolge. Der
  Wechsel folgt auf 16 Gelegenheiten zum Kontaktwachstum.
* Alle zehn Verfahren mit beiden bisherigen Schreibprofilen im Training.
  Im Betrieb einheitlich signed. 256 Epochen, 24.576 Wortreize
  und 18.432 Paarungen pro Modell. Die lokalen Anpassungen und die
  maximale Kontaktzahl bleiben gleich.

## Vier getrennte Gütemaße

Wir prüfen erst jedes der acht Tiere direkt aus Ruhe, dann jedes Tier
mit gegebenem Modalverb direkt aus Ruhe. In zwei separaten Sitzungen
gibt es anschließend 256 Sätze ausschließlich ab Tiername oder 256
Sätze ausschließlich ab Tier und Modalverb, jeweils ohne Neustart.
Pro Sitzung 32 gemischte Kopien der acht Fälle, ab 940000 + Grundgraph.
Eigene Fehler wirken bis zum Sitzungsende weiter. Ein Gleichstand
beendet eine fortlaufende Sitzung mit Verlust der fehlenden Antworten.
Bei Einzelaufgaben betrifft er nur diese eine Aufgabe.
Zusätzlich läuft die gemischte Kontrollprüfung mit beiden Promptarten
wie im vorigen Versuch.

Auf 16112 bis 16117 und beiden Zuordnungen verwenden wir im Test mit
Modalverb nur das erste geübte Modalverb je Tier. Wir wählen die höchste
Mindestquote über die vier Maße, dann die höchste mittlere Quote.
Gleichstände gehen an die Variante mit mehr vollständig gelösten
Grundgraphen, dann an konstante Gruppen, größere Gruppen, signed
und schließlich den alphabetisch früheren Namen. Die gemischte
Prüfung geht nicht in die Auswahl ein.

Auf 16118 bis 16137 und beiden Zuordnungen verwenden wir für sämtliche
vorgegebenen Modalverben ausschließlich die zurückgehaltenen Paare.
Wir vergleichen den Kandidaten mit 24er-Gruppen unter beiden Schreib-
profilen und mit einzelnen Sätzen unter der früheren Schreibregel.
Für den Start aus Ruhe verlangen wir gegenüber 24er-Gruppen mit dem
gleichen Schreibprofil mindestens 32 zusätzliche korrekte Fortsetzungen
ab dem Tier von 320 und mindestens 14 positive Grundgraphen. Beim
freien Strom tolerieren wir höchstens zwei Prozentpunkte Verlust.
Für die Qualität verlangen wir 95 % in jedem der vier Maße. Als
separate Wiederholung zum Effekt der früheren Schreibregel gegenüber
signed bei 24er-Gruppen gelten 1 Prozentpunkt Gewinn bei mindestens
14 positiven Grundgraphen in der gemischten Prüfung.

Auf dem Kandidaten wiederholen wir E- und I-Blockaden, vier
I-Quellentausche, eine Sitzung ohne neue Spuren und die Kontrolle
zufälliger Quellenwahl bei gleichem Vorzeichen, Ziel und Zeitpunkt.
Für einen Nutzen gegenüber den Quellkontrollen und dem Aussetzen der
Schreibvorgänge gelten jeweils 512 weitere richtige Antworten über
beide reinen Ströme von insgesamt 20.480 und mindestens 14 positive
Grundgraphen. Alle Zahlen gelten nur für diese synthetische Testwelt.
