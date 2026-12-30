# Erzielen gleichbedeutende Wörter mit gemeinsamen Beispielen mehr Transfer?

Vor den neuen Läufen. In der [ersten Untersuchung](dialog-words-rule-combinations.md) fehlt zwei Verben gleicher Funktion jeder gemeinsame Positionsausdruck. Wir verändern ihre Übungsgelegenheiten und messen, ob sich die Wirkung bekannter Wörter leichter übertragen lässt. Anregung ist die [Untersuchung erlernter Äquivalenz bei räumlichen Unterscheidungen](https://pmc.ncbi.nlm.nih.gov/articles/PMC5324609/). In NERVA geht es um die Verteilung der Lernerfahrung. Wir treffen keine Annahme über eine notwendige Hirnregion.

## Gleiche Antworten, verschiedene Überlappung

Wir behalten die vier Entwicklungsstarts 16530 bis 16533, die zwölf geübten und vier ausgesparten Anweisungen pro Graph, die 86 Eingangs- und Ausgangsports und den `fast`-Lernplan. Es gibt 2.160 Updates zu je 24 Fragen. Die Reihenfolge der Wortpaare und der korrekten Antworten bleibt identisch. Jedes Verb und jedes Positionswort kommt gleich oft vor und verlangt ebenso oft die erste wie die zweite Position. Die Anordnung der Fragen im Batch bleibt erhalten.

* `bridge` übernimmt die frühere Verteilung. Ein Paar gleichbedeutender Verben hat keine gemeinsamen Positionswörter, das andere alle vier.
* `first` lässt für jedes Verb genau eine der beiden Anweisungen aus, die das erste Inhaltswort zum Ergebnis haben. Beide Paare gleichbedeutender Verben haben je zwei Positionswörter gemeinsam. Ebenso teilen gleichbedeutende Positionswörter je zwei Verben.
* `second` macht dasselbe für Anweisungen mit dem zweiten Inhaltswort als Ergebnis.

Bei `first` und `second` haben alle vier neuen Anweisungen innerhalb eines Netzes dieselbe Zielposition. Wir berichten beide Richtungen separat. Keine dieser Einzelprüfungen belegt eine allgemeine wechselnde Auswahl. Die Änderung der gemeinsam geübten Fälle verteilt auch die Lücken anders über die Verben.

## Gleiche Fragen vergleichen

Die beiden neuen Pläne haben jeweils genau zwei ausgesparte Befehle mit `bridge` gemeinsam. Die beiden Schnittmengen zerlegen die vier Zielbefehle der ursprünglichen Prüfung. Pro Start und neuem Wortpaar gibt es daher zwei Vergleiche auf jeweils **denselben zwei** ungeübten Befehlen. Jeder Vergleich zählt nur bei zwei richtigen Antworten einschließlich Punkt.

Der Hauptvergleich verwendet den gewöhnlichen Sprachverlust. Die vier vorhandenen `fast-bridge`-Läufe werden mit derselben Programmdatei und identischer Auswertung einbezogen. Wir verlangen insgesamt mindestens 24 zusätzliche vollständige Gruppen von 96, einen strikten Zuwachs in mindestens drei der vier Starts und bei den neuen Plänen mindestens 72 von 96 vollständige Gruppen auf den zwölf bekannten Anweisungen. Eine zusätzliche Auswertung vergleicht dieselben drei Verteilungen mit dem paarweisen Lernterm für den ersten Antwortteil bei verschiedenen Zielwörtern. Diese Netze erhalten 19.440 zusätzliche Gewichtseinheiten pro Graph. Die Zusatzprüfung ersetzt das Hauptkriterium nicht.

Die vier Starts waren bei Wahl der Verteilung bekannt. Das Ergebnis dient der Entwicklung. Vollständigkeit über alle 16 Befehle und die beiden einzelnen Zielpositionen werden je Modell geprüft. Eine spätere Bestätigung benötigt neue Anfangsgraphen.

[Code](tools/dialog_word_rule_overlap.py) · [Prüfung der Übungsinhalte](tools/test_dialog_word_rule_overlap.py)
