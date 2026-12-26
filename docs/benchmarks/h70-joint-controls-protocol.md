# H70-F · Zusatzkontrollen zur Öffnung des Gatters und zur Fülllänge

Diese Zusatzanalyse wurde nach den [ersten Messungen](h70-joint.tsv)
geplant. Sie ist explorativ. Das Gatter aus F hat die Koeffizienten
(−0,5, 12, 9, 8). Bei einem Spurbetrag ab 0,001 beträgt seine Stärke
in reeller Arithmetik mindestens 0,982 (NERVA_Math `483f68e`).
Außerdem sinkt der vollständige Erfolg bei 64 Fülltokens in beiden
Kohorten auf unter zwei Prozent.

## Zwei Fragen

1. Wie schneidet eine konstante Schreibstärke bei derselben
   Trainingsvorschrift für den Lesekopf ab?
2. Wie viel des Einbruchs bei Länge 64 lässt sich mit einem auf diese
   Länge vorbereiteten Kopf beheben?

Wir verwenden dieselben Belegungen, Graphen, Schlüssel als Fülltokens,
Verzweigungen und Zähler wie in [F](h70-joint-protocol.md).
Es gibt keine neue Suche nach Gatterparametern.

| Arm | Gatter | Fülllängen im Kopftraining |
|---|---|---|
| Half | Konstant 0,5 | 0 und 16 |
| Open | Konstant 1 in FP32 | 0 und 16 |
| JointLong | F | 0, 16 und 64 |
| OpenLong | Konstant 1 in FP32 | 0, 16 und 64 |

Die beiden Konstanten werden über die unveränderte Runtime mit
Koeffizienten (0, 0, 0, 0) und (64, 0, 0, 0) realisiert. Auch bei
offenem Gatter hängt der Schreibbeitrag von der lokalen Koaktivität ab.
Die erweiterten Köpfe erhalten zusätzlich zu allen bisherigen
Trainingsbeispielen die 64er-Präfixe derselben Trainingsfolgen und damit
50 % mehr Zeilen. Der Längenvergleich erfasst auch diesen Unterschied.

Wir berichten die vollständige Erfolgsquote pro Länge für alle Arme
und vergleichen die Zahl der Graphen mit höherer Quote. Bei den
erweiterten Köpfen ist Länge 64 eine Prüfung mit anderen Füllfolgen
innerhalb der trainierten Längen. Wir ändern die ursprünglichen
Entscheidungskriterien von F nicht.
