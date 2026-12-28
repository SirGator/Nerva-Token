# Wie lange muss der erste Reiz wirken?

Eine [Ruhephase](direct-local-rest.md) vor dem ersten Wort löste
das Startproblem kaum. Nun ändern wir die Zahl der Rechenschritte
mit aktivem Reiz bei jedem Wort. Alle 21 Ein- und Ausgänge bleiben
fest. Keine neuen Zellfunktionen und keine gesonderte Behandlung
von Satzanfängen bei der Verwendung.

## Auswahl

Auf sechs Graphen 16246 bis 16251 mit beiden Verbzuordnungen
testen wir drei bis sechs Schritte pro Wort in Lernen und Anwendung.
Wir kreuzen drei bestehende Profile mit den Plänen 24 und mix2.

* Gleichmäßige Verstärkung 3 in allen vier Bereichen.
* Wie zuvor, aber Faktor 1 an erregenden inneren Quellen.
* Eingänge 3, innere Erregung 1, innere Hemmung 17 und Rückkopplung
  1 mit steiler Freisetzung und tatsächlich übertragenem Quellsignal.

Die übrigen Einstellungen folgen dem [regionalen Test](direct-local-flow.md).
Alle sehen 256 Epochen mit denselben je 24 Sätzen und drei Paaren pro
Satz. Der Rechenaufwand wächst mit der Zahl der Schritte. Die Prüfung
verwendet zunächst nur angebotene Paare. Wir wählen unter den Varianten
mit mehr als drei Schritten nach der kleinsten der vier Quoten, dann
dem Mittel, der Zahl der fehlerfreien Graphen, kürzerer Dauer und
alphabetisch früherem Profil.

## Bestätigung

Auf 16252 bis 16271 vergleichen wir das gewählte Profil mit allen
vier Dauern, dazu beide gleichmäßigen Referenzen mit drei Schritten.
Bei Eingabe von zwei Wörtern bleiben alle geprüften Tier-Modal-Paare
im Lernen ausgespart. Je 320 Einzelstarts ab Tier und ab Wortpaar
sowie je 10.240 Aufgaben im fortlaufenden Strom ab Tier und ab Paar.
Der gemischte Strom ist eine zusätzliche Diagnose.

Mindestens zehn Prozentpunkte Verbesserung der kleinsten Quote
gegenüber drei Schritten im selben Profil, höheres Mittel auf
mindestens 14 von 20 Grundgraphen und kein Einzelverlust über
zwei Prozentpunkte. Für hinreichende Qualität mindestens 95 % in
jeder der vier Aufgaben. Als Kontrollen dienen neu gelernte
Zufallsquellen mit gleichem Vorzeichen und Zeitpunkt, getrennte
Sperren beider Polaritäten, vier Vertauschungen hemmender Kontakte
und abgeschaltete Kurzzeitschreibvorgänge. Für einen Beitrag in
beiden Strömen zusammen mindestens 512 zusätzliche richtige Folgen
und 14 positive Grundgraphen. Berichtet werden auch Zeit und
Speicher der Prozesse.
