# Laufende Entscheidungen und Abstand der nötigen Hinweise

Mit [veränderten gemeinsamen Anfangsstärken](direct-local-stability.md)
gelangen alle aufeinanderfolgenden Paare. Wir prüfen die Dauer des
Effekts und die Abhängigkeit von erregenden und hemmenden Verbindungen
auf 20 neuen Graphen 15888 bis 15907. Gleiches lokales Training der
vier Einzelaufgaben in beiden Wörterbüchern mit Profil 17/1/17/4/1,
Abstand 32, 1.024 Durchgängen, beiden Skalen 0,5 und Rate 0,003.

## Durchgehende Folgen

Die vier Aufgaben in der Reihenfolge 0010203112132233 enthalten
zyklisch jedes Paar genau einmal. Wir verwenden 16 Umläufe, zusammen
256 Aufgaben oder 1.024 Tokens je Modell. Zwischen Aufgaben bleibt
die Dynamik aktiv. Jedesmal werden Farbe und Anweisung eingegeben, die
zwei freien Entscheidungen werden wieder als Eingabe zugeführt.
Bei falscher Entscheidung wird nichts korrigiert. Bei Gleichstand
endet die Folge und alle verbleibenden Aufgaben gelten als falsch.
Kein Fallback, kein Herausfiltern einzelner Ausgänge.

Wir prüfen alle 10.240 Aufgaben und berichten zusätzlich die Zahl
vollständig richtiger Graphen über beide Wörterbücher. Als Ziel gelten
mindestens 16 von 20 vollständig richtig und mindestens zwölf Graphen
mehr als bei zufälliger Quellwahl mit gleichem Zeitpunkt und Vorzeichen.

## Kontrollen

* Die bisherigen Eingriffe in die neuen erregenden bzw. hemmenden
  Kontakte und vier Vertauschungen der I-Quellen. Zusätzliche
  Eingriffe in die innere Erregung, innere Hemmung und Rückkopplung
  der fünf Ausgänge. Sie betreffen die alten Verbindungen der
  jeweiligen Quellgruppe. Wir prüfen auch die erlernten Grundströme.
* Für hemmende Quellen verlangen wir 0,03 und 14 Siege beim Vergleich
  der Wahrscheinlichkeit mit dem Mittel der Vertauschungen. Diese
  Wahrscheinlichkeit wird pro Aufgabe aus den beiden Zielwerten auf
  der jeweiligen laufenden Vorgeschichte bestimmt. Falls der erste
  Gewinner falsch ist, berechnen wir auf einer vorübergehenden Kopie
  den zweiten Wert nach der richtigen Farbe. Für die spätere Folge
  bleibt die tatsächlich gewählte Farbe maßgeblich. Temperaturfaktor
  0,09375.
* Zusätzlich setzen wir 1, 2, 4, 8 oder 16 Ticks ohne Reiz **zwischen**
  der ersten Farbe und der Anweisung. Ansonsten identische Folge.
  Die synaptischen Spuren werden entweder normal geschrieben oder nach
  jedem Tick gelöscht. Das Löschen ist eine diagnostische Intervention.
  Ein robuster Abstand erfordert mindestens 95 % richtige Folgen und
  mindestens 16 Graphen mit mindestens 95 % richtiger Folgen in beiden
  Wörterbüchern. Für den Nutzen von Spuren bei einem Abstand verlangen
  wir fünf Prozentpunkte mehr richtige Folgen und 14 Siege. Alle
  Abstände werden berichtet. Die Pausen wurden nicht trainiert.
