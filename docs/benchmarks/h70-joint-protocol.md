# H70-F · Behalten und Ersetzen gemeinsam lernen

Vorabplan nach [H70-E](h70-update.md). Die neue Aufgabe verlangt die
letzte gültige Zuordnung. Ein einzelner Schlüssel ohne nachfolgenden
Wert hat keine verbindliche Wirkung. Die lokale Regel erhält dieselben
Aktivitäten und Spuren wie in [H70-D](h70-local-protocol.md). Sie sieht
weder diese Aufgabendefinition noch ein externes Schreibsignal.

## Training und Auswahl

Wir verwenden die bisherigen 54 Trainingsbelegungen und 12 separaten
Validierungsbelegungen in je vier Rotationen. Jede Folge enthält vier
Paare, dann 0 oder 16 reine Schlüsseltokens wie in E. Füllseed nach
Rotation im Training 731, 733, 739, 743 und in der Validierung 751,
757, 761, 769. Aus demselben Präfix wird der unveränderte Zustand und
jeder zulässige Wechsel eines Wertes abgefragt. Schlussmarker und
Abruf aller vier Schlüssel aus Ruhe entsprechen E.

Während der Anpassung sind Änderungen nur erlaubt, wenn **Ausgangs-
und Endbelegung derselben Datenteilmenge angehören**. Pro Rotation
und Länge sind das 290 gerichtete Wechsel im Training und 24 in der
Validierung. Alle unveränderten Präfixe gehen unabhängig von der Anzahl
zulässiger Wechsel ein. Dies verhindert, dass Testbelegungen als neue
Zielbelegungen in die Suche eingehen. Die möglichen Änderungen sind
ungleich über die vier Schlüssel verteilt.

Für jeden Kandidaten wird auf jedem Graphen ein gemeinsamer linearer
Ridge-Kopf wie in D angepasst. Die vier Antworten vor der Änderung
erhalten jeweils Gewicht sechs. Nach jeder Änderung erhält die neue
Antwort Gewicht drei und die drei anderen erhalten je Gewicht eins.
Das entspricht 24.288 Zeilen inklusive Wiederholungen pro Kopf.
Der Kopf sieht nur neuronale Antworten. Die Gewichtung gilt ausschließlich
beim Training.

Wir starten bei den vier Koeffizienten aus D (−3, 12, 0, 8). Es gelten
die vier Suchrunden, Schrittweiten, Reihenfolge und strikte
Verbesserungsregel aus D. Für alle 33 Bewertungen gelten die Graphen
881 und 883. Die Validierungs-NLL stammt aus den vierfachen Ridge-Scores
mit Softmax. Wir mitteln getrennt über Antworten vor der Änderung, den
neuen Wert und die unveränderten Werte danach. Diese drei Mittel,
beide Längen und beide Graphen werden jeweils gleich gewichtet.
Die Testdaten dienen keiner weiteren Auswahl.

## Sechs Vergleiche

| Arm | Schreibregel | Lesekopf |
|---|---|---|
| Baseline | D | D |
| HeadOnly | D | Neues gemeinsames Kopftraining |
| GateOnly | F | Exakt derselbe eingefrorene D-Kopf wie Baseline einschließlich Standardisierung |
| Joint | F | Neues gemeinsames Kopftraining |
| ActivityOnly | F mit c₂ und c₃ auf null | Neues gemeinsames Kopftraining |
| Erased | Spur vor dem Abruf gelöscht | Derselbe Kopf wie Joint |

HeadOnly prüft den Nutzen des neuen Kopftrainings insgesamt. Dazu gehören
mehr Beispiele und andere Füllfolgen. GateOnly prüft den direkten
Austausch ohne Neukalibrierung. Joint und HeadOnly vergleichen die
Gatter bei gleicher Trainingsvorschrift und jeweils passendem Kopf.

## Prüfung auf Änderungen

Wir übernehmen die Bedingungen und [Zähler aus E](h70-update-protocol.md)
einschließlich der 15 Testbelegungen in 16 getrennten Reihenfolgen mit
allen acht möglichen Wechseln. Von 120 möglichen Endbelegungen mit
Vielfachzählung gehören 87 zum Training, 17 zur Validierung und 16 zum
Test. Ausgangsbelegungen und vollständige Testfolgen bleiben getrennt.

* Bisherige Kohorte mit Graphseeds 801, 809, 811, 821, 823, 827, 829,
  839, 853, 857 und Füllseeds 911, 919. Baseline muss den Arm Learned
  aus E je Zelle exakt reproduzieren.
* Neue Kohorte mit Graphseeds 1009, 1013, 1019, 1021, 1031, 1033,
  1039, 1049, 1051, 1061 und Füllseeds 929, 937. Sie prüft neue
  Initialisierungen und Füllfolgen mit derselben Grammatik und denselben
  Testbelegungen.

Der primäre Anteil ist die Zahl vollständiger Treffer vor und nach beiden
alternativen Änderungen geteilt durch alle 960 Fälle pro Zelle. Jeder
Vergleich gilt separat pro Kohorte bei mindestens **8 von 10 Graphen**,
jeweils nach Mittelung über beide Füllfolgen, bei **beiden** Längen
0 und 16. Bei Länge null sind die beiden Füllfolgen identisch.

1. Joint liegt mindestens zehn Prozentpunkte über Baseline. Gleichzeitig
   dürfen die Quote vollständig richtiger Vorabfragen und die Einzelquote
   unveränderter Antworten danach jeweils höchstens fünf Punkte sinken.
2. Joint liegt mindestens fünf Punkte über HeadOnly.
3. HeadOnly liegt mindestens zehn Punkte über Baseline.

Länge 64 ist eine explorative Prüfung jenseits der angepassten Längen.
Der vollständige Erfolg ist strenger als eine einzelne richtige Änderung.

## Transfer auf mehrdeutige Eingaben

Zusätzlich werten wir die sechs Arme auf den bisherigen zehn Graphen
mit den gemischten Füllfolgen 901 und 907 aus D aus. Wir vergleichen
64 Tokens vor und nach den vier Paaren. Baseline muss die D-Zähler
von Learned reproduzieren. D bewertet die ursprünglichen Werte. Bei
nachfolgender Ablenkung können scheinbar gültige neue Paare auftreten.
Wo der letzte gültige Wert vom ursprünglichen abweicht, zählen wir
Antworten nach beiden Regeln und den dritten Wert getrennt. Dies ist
eine explorative Auswertung eines Regelkonflikts. Es gibt keinen
externen Hinweis, welche Lesart beabsichtigt ist.
