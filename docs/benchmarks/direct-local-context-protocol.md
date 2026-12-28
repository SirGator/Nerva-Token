# Wie verändert die Vorgeschichte beim Lernen das frühe Satzende?

Der [Pausentest](direct-local-delay.md) und die [Übertragung der
Kontaktwahl](direct-local-complementary-protocol.md) zeigen zwei häufige
Fehler. Bei kurzen Abständen erscheint oft schon ein Punkt. Bei großen
Abständen ist die Farbe oft falsch. Die Ausbildung startet bisher bei
jedem Vierwortsatz aus Ruhe, im Betrieb folgt ein Satz direkt auf den
vorherigen. Wir testen diese Abweichung.

## Faktoren

Ein Lernfenster enthält wie bisher vier Sätze, je einmal alle vier
Eingaben. In jeder Epoche mischen wir ihre Reihenfolge mit SplitMix64
ab 920000 + Grundgraph. Beide Zuordnungen und alle Varianten sehen
dieselbe Reihenfolge. Die Menge bleibt bei 1.024 Fenstern, 16.384
Eingaben und 12.288 lokalen Paarungen. Die bisherigen drei Übergänge
je Satz bilden die Lernbeobachtungen. Zwischen dem letzten und ersten
Wort zweier verschiedener Beispiele geben wir keine Paarung vor.
Alle 32 Epochen besteht eine Gelegenheit zur lokalen Einzelwahl.

* **Ruhe** setzt das Netz wie bisher vor jedem Satz zurück.
  **Fortlaufend** setzt es nur zu Beginn des Fensters zurück.
  Am Satzende wirken Aktivitäten und Spuren weiter. Die erste Farbe
  folgt ohne Pause auf das Satzende.
* Die Abstände folgen wie zuvor dem Rhythmus 0, 4, 1, 3 und 2 über
  die Epochen. **Alle** benutzt diesen Abstand bei allen drei
  Übergängen im Satz. **Wechsel** benutzt ihn nur bei einer der drei
  Stellen, wechselnd mit Satznummer und Fünferblock. **Hinweis**
  benutzt ihn ausschließlich zwischen erster Farbe und Anweisung.
  Die letzte Variante liefert dem Trainingsablauf aufgabenspezifisches
  Wissen über den Ort der Pause. Keine dieser Regeln ändert den
  lokalen Lernalgorithmus. Wechsel und Hinweis kosten gleich viele Ticks.
* Alle Varianten lernen zuerst mit `signed`, dem Schreibprofil im
  Betrieb. Für die spätere Prüfung kommt die bisherige Ausbildungsregel
  als getrennte Kontrolle hinzu.
* Eigenanteile an Eingabe und inneren Zellen sind 0,60/0,50,
  0,75/0,30, 0,75/0,50 oder 0,90/0,30. Ausgänge bleiben bei 0,30.

## Auswahl und Prüfung

Auf 16026 bis 16031 prüfen wir die 24 Kombinationen unter beiden
Zuordnungen. Gemischte Pausen wie im vorigen Versuch. Wir wählen
nach der kleinsten Trefferzahl über die vier Abstände, dann der
Gesamttrefferzahl, dann vollständigen Grundgraphen. Bei Gleichstand
bevorzugen wir aufgabenunabhängige Zeitpläne, geringere Schrittzahl,
fortlaufende Verarbeitung und kleinere Eigenanteile in der Reihenfolge
Eingang und innen. Wir berichten außerdem die beste Bedingung ohne
vorgegebene Stelle der Pause.

Auf 16032 bis 16051 vergleichen wir für die gewählten Eigenanteile
die sechs Kombinationen aus Verlauf und Abstand mit `signed`. Außerdem
die gewählte und die bisherige zeitliche Bedingung mit früherem
Schreibprofil, die bisherige Kombination 0,60/0,50 bei identischem
Mischen sowie den besten aufgabenunabhängigen Kandidaten. Identische
Kombinationen nur einmal. Je Modell 256 Aufgaben ohne Neustart, je 64
mit 0, 1, 2 und 4 stillen Schritten, freie Rückkopplung von Farbe und
Satzende. Keine Pausen außerhalb der beiden Hinweise in der Prüfung.

Primär zählt der Effekt der fortlaufenden Entwicklung gegenüber Ruhe
bei sonst identischer gewählter Zeitverteilung und gleichen Zellwerten
mit `signed`. Wir verlangen mindestens 512 Treffer mehr bei mindestens
14 positiven Grundgraphen und mindestens eine Halbierung vorzeitiger
Punkte. Die Qualitätsgrenze bleibt bei 95 % vollständigen Folgen je
Abstand und insgesamt. Getrennt prüfen wir gegen die bisherige
Ausbildung denselben Gewinn ohne die Zusatzbedingung zum Punkt.
Bei der Wahl sperren wir ferner die neu gewachsenen E oder I, vertauschen
viermal die hemmenden Quellen und löschen in einer weiteren Sitzung
die temporären Spuren nach jedem Tick. Für einen Nutzen der richtigen
hemmenden Zuordnung oder der Spuren gleiches Gewinnkriterium von 512
und 14 positiven Graphen. Alle Kriterien gelten nur für diese
synthetische Fünf-Token-Aufgabe.
