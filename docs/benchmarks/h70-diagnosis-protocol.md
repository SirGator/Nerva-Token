# H70-C · Wo geht die Information verloren?

Vorabplan für den Anschluss an [den intrinsischen Versuch](h70-intrinsic.md).
Der Endpunkt bei 1.024 Fülltokens ist bereits bekannt. Für die neuen
Vergleiche bleiben Graph, intrinsische Regel und Datenteilung unverändert.

## Aufbau

* NERVA `80ffe57`, 128 Neuronen, 2.048 Kanten, vier interne Schritte,
  Retention 0,9995. Graphseeds 801, 809, 811, 821, 823, 827, 829, 839,
  853 und 857.
* Vier Paare, dann die ersten **0, 1, 4, 16, 64, 256 oder 1.024** Tokens
  derselben mehrdeutigen Füllfolge aus [B2](h70-stream-protocol.md).
  Die Füllseeds 901 und 907 bleiben vom Training getrennt. Es folgt
  der Schlussmarker. Für die lange Strecke bleibt der Aktivitätsreset
  unmittelbar nach dem 512. Fülltoken erhalten. Alle Anfragen starten
  aus Ruhe und sehen nur den jeweiligen Kantenzustand.
* 54 Trainingsbelegungen in vier Rotationen. 15 getrennte Testbelegungen
  in 16 unbekannten Reihenfolgen mit vier Abfragen pro Präfix.
  Die Abfragen teilen sich Präfixe. Bei Länge null sind die beiden
  Füllfolgen identisch. Die Auswertung zählt Graphen als Replikate.

## Eingriffe

Der bisherige gemeinsame lineare Lesekopf ist auf die Längen 0 und 16
mit Füllseed 701 angepasst. Alle Eingriffe nach den acht Eingabetokens
beginnen mit genau derselben intrinsisch erzeugten Spur.

| Arm | Zustand beim Abruf | Lesekopf |
|---|---|---|
| Intrinsic | Normale lokale Regel einschließlich Marker | Bisheriger Kopf |
| Erased | Spur gelöscht | Bisheriger Kopf |
| DecayOnly | Ab dem letzten Wert nur noch Zerfall für d + 1 Schritte | Bisheriger Kopf |
| BeforeMarker | Normale Füllstrecke, am Marker nur ein Zerfallsschritt | Bisheriger Kopf |
| Matched | Wie Intrinsic | Je Länge neu auf Trainingsbelegungen mit Füllseed 701 angepasst |
| MatchedErased | Spur gelöscht | Derselbe längenspezifische Kopf |

DecayOnly isoliert die kumulierte Wirkung der späteren Schreibvorgänge
samt ihren Rückwirkungen auf die Aktivität. BeforeMarker isoliert das
letzte Schreiben. Beim längenspezifischen Kopf ändern sich auch Anzahl
und Verteilung der Trainingsbeispiele. Er ist eine diagnostische Sonde.

## Messung und vorab festgelegte Kriterien

Ein Schreibpaar unterscheidet sich nur im Wert des abgefragten Schlüssels.
Ein Abfragepaar verlangt unterschiedliche Antworten aus demselben Präfix.
Jeweils müssen beide Antworten stimmen. Pro Graph und Füllfolge gibt es
960 Einzelantworten, 992 Abfragepaare und 128 Schreibpaare.

Ein Kriterium gilt bei mindestens **8 von 10** Graphen. Pro Graph
mitteln wir über beide Füllfolgen. Jede genannte Differenz muss auf
**beiden Paarmaßen mindestens 20 Prozentpunkte** betragen.

1. Sofortabruf bei d = 0 aus Intrinsic gegenüber Erased.
2. Interferenz bei d = 1.024 aus DecayOnly gegenüber Intrinsic.
3. Gewinn durch Anpassung des Lesekopfs bei d = 1.024 aus Matched
   jeweils gegenüber Intrinsic und MatchedErased.

Zusätzlich messen wir den quadratischen Mittelwert (RMS) der Spur,
ihrer Differenz zur reinen Zerfallskontrolle, der Differenz zwischen
den Spuren eines Schreibpaares und der Differenz der entsprechenden
neuronalen Antworten. Wir mitteln die Quadrate über alle zugehörigen
Paare bzw. Präfixe und Komponenten vor dem Wurzelziehen. Der
Sättigungsanteil zählt Kanten am Clip ±0,9. Diese Diagnosen und die
Zwischenlängen sind explorativ. Messbare Unterschiede allein belegen
keinen nutzbaren Abruf. Ein negatives Ergebnis beim Sofortabruf kann
auch durch die Abfrage oder den Lesekopf entstehen.

Die bisherigen Zähler von Intrinsic und IntrinsicErased in der
mehrdeutigen Bedingung bei d = 1.024 müssen exakt reproduziert werden.
