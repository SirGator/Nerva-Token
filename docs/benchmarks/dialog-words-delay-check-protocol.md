# Prüfplan für Reizabstand und zustandsabhängige Aktualisierung

Der Entwicklungsversuch mit drei Starts hat eine Kombination der
vorhandenen Zellregel mit einer breiten Verteilung der Abstände
hervorgehoben. Bevor die folgenden 20 Starts trainiert werden, legen wir
Aufgabe, Kontrollen und praktische Schwellen fest. Der Versuch prüft
eine vorübergehende Zeitspanne bei der Erkennung von Reihenfolge.

## Vier Bedingungen je Start

Je Start 16808 bis 16827 dieselben 54 Neuronen, 945 Synapsen, 18
Trainingsnamen, zwölf neue Namen und dieselben 58.752 Trainingsfragen
in gleicher Reihenfolge. [Aufgabe und Messung](dialog-words-distance.md)
und [Lernfolge](dialog-words-delay-training.md) bleiben erhalten.

* `spread` verwendet vor `?` ab dem ersten Update die Pausenliste
  0, 2, 4, 4, 6 und 8 innerhalb jedes Batches. Die ungeraden
  Intervalle kommen beim Training nicht vor.
* `four` verwendet an derselben Stelle immer vier Takte.
* `more` beginnt mit dem Koeffizienten −6 für die vorherige
  Aktivität in der Update-Regel der Zellen.
* `learn` beginnt mit −4 wie im vorherigen Versuch. Alle drei
  Gate-Parameter bleiben in beiden Fällen trainierbar. Der Eingangs-
  und der konstante Anteil beginnen bei 8 und −0,5.

Jedes Netz hat pro Frage im Mittel vier zusätzliche stille Takte.
Alle Kombinationen laufen bis zum Ende von 2.448 Updates.
Die ausgegebene Zahl und der Punkt müssen frei erzeugt werden.

## Vorab festgelegte Auswertung

Ein Name zählt nur dann, wenn **alle zwölf Antworten bei jeder der
neun Pausendauern von null bis einschließlich acht Takten** stimmen.
Pro Graph sind zwölf Erfolge möglich, über 20 Starts zusammen 240.
Die 108 Antworten je Name sind voneinander abhängig.

Primär vergleichen wir `spread-more` mit `spread-learn`. Wir verlangen
mindestens 48 zusätzliche Namen und eine Verbesserung bei mindestens
zwölf Starts. Sekundär verlangen wir beides auch gegenüber `four-more`.
Zusätzlich gilt der Plan erst dann als zuverlässig, wenn er insgesamt
mindestens 120 Namen und in wenigstens 16 Starts jeweils mindestens
sechs Namen löst. Gleichstände zählen nicht als Verbesserung.

Ergänzend berichten wir Ergebnisse bei ausschließlich geraden oder
ungeraden Abständen, mit zwölf Takten zusätzlich, unter den
Zustandseingriffen, sowie die volle wechselseitige Unterscheidung
beider Richtungen eines Paars. `four-learn` vervollständigt den Vergleich.

[Versuch und Auswertung](tools/dialog_word_delay_check.py) ·
[Tests](tools/test_dialog_word_delay_check.py)
