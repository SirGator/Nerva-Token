# Zeitrobustheit für alle 65 Zwischenabstände

In der Suche über vier Zeitpläne und zehn Zellinitialisierungen an
drei Entwicklungsstarts blieb bei `wide-r10` die Antwort für 21 von
36 neuen Namen an **14** abgefragten Dauern bis einschließlich 64
Takten richtig. Für die vielen dazwischen liegenden Dauern und neue
Starts ist das offen.

## Vorab festgelegter Versuch

20 weitere Starts 16848–16867. Pro Start exakt dieselben 2.448 Batches
zu 24 Aufgaben mit den 18 bekannten Namen, immer dieselben 12 neuen
Namen. Direkte Ports, 32 interne Zellen, ein Takt pro Buchstabe,
zwei zusätzliche Takte vor der ersten Antwort. Der Graph lernt ohne
Änderung der Zellgleichung und ohne externe Uhr. Die Pause kommt
zwischen erstem Namen und Fragezeichen, z. B. `AB … ?BA`.
Das Training variiert ausschließlich zwei Bedingungen.

* Startwert des rekurrenten Anteils der Zellaktualisierung −10 oder −8.
  Beide verwenden Eingangsfaktor 8 und Offset −0,5.
* `wide` setzt innerhalb jedes Updates zweimal die Liste
  `0 2 4 6 8 12 16 24 32 32 64 64` ein, `fixed` stets 22 Takte.
  Der Mittelwert ist in beiden Fällen 22. Das sind 1.292.544
  zusätzliche neuronale Takte pro Graph. Kein Dauerhinweis im Text.

Die 80 Graphen werden nach dem letzten Update eingefroren. Das Netz
erzeugt selbst zwei Zeichen. Ein Name zählt bei einer Dauer, wenn die
Antwort auf die passende Frage `1.` und auf alle elf anderen `2.`
lautet. Geprüft werden **alle ganzzahligen Dauern 0 bis 64**,
einschließlich der 55 im breiten Plan nie geübten Dauern.
Ein durchgehend gelöster Name verlangt alle 780 richtigen Antworten.

## Entscheidung

Primär muss `wide-r10` gegenüber `wide-r8` mindestens 48 zusätzliche
Namen von 240 durchgängig lösen und in wenigstens 12 der 20 Starts
besser abschneiden. Dieselben beiden Bedingungen gelten sekundär
gegenüber `fixed-r10`. Ein separates Zuverlässigkeitsziel verlangt
insgesamt wenigstens 120 durchgehende Namen und wenigstens sechs in
16 Starts. Wir berichten alle vier Bedingungen. Die Grundgesamtheit
sind gepaarte Starts mit neuen Graphen und Namensaufteilungen.

Diagnosen umfassen die 14 früheren Dauern mit und ohne Zustandsanteile,
ungeübte Zeiten, Dauer 22 sowie die Fortsetzung über 64 hinaus.
Eine Änderung des ersten Reizzeitpunkts, fremde Buchstaben und natürliche
Sprache sind separate Fragen. Eine erfolgreiche Leerpause würde für sich
keine dieser Fähigkeiten belegen.
