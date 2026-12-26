# H70-O · Welchen Effekt hat ein einzelnes Synapsenpaar?

Die [Hauptmessung](h70-credit.tsv) änderte bei gemischten Füllern im
laufenden Modell netto 45 von 38.400 vollständigen Fällen zugunsten
von Credit. Die folgende Zusatzanalyse entstand nach Sichtung dieser
Ergebnisse. Sie untersucht einzelne Paare und die kontinuierlichen
Ausgaben des bestehenden Lesekopfs. Die Hauptentscheidung bleibt bestehen.

## Auswahl ohne Zielantwort

Wir verwenden Graphen, Vorhersagezustände, Reihenfolgen und alle acht
64er-Folgen aus dem [Versuchsplan](h70-credit-protocol.md). Pro Präfix
prüfen wir ausschließlich die beiden möglichen Ersetzungen jedes der
vier Schlüssel, also 1.920 Fälle je Graph, Folge und Kontext. Wir
bilden dieselben Paare wie im Hauptversuch. Nur Gruppen mit mindestens
zwei verschiebbaren Paaren mit ungleichen Scores sind zugelassen.

Für **Top** wählen wir über alle zulässigen Gruppen das Paar mit der
größten absoluten Differenz der beiden Fehlerscores. Bei Gleichstand
entscheidet die erste Stelle in der bestehenden Gruppen- und Paarfolge.
**Other** ist ein pseudozufällig ausgewähltes anderes Paar desselben
Zielneurons und Vorzeichens. Die Auswahl kennt keine Zielantwort.
Für beide gilt der kleinere der beiden symmetrischen Spielräume.
Falls keine solche Gruppe vorliegt, zählen wir den Fall als ausgelassen.

## Wirkung auf die Antwort

Wir starten vier Kopien am identischen Zustand nach dem letzten
Werttoken. Wir verschieben bei Top und Other je einmal zur Kante
mit höherem Score und einmal in die Gegenrichtung. Alle übrigen
Kanten beginnen mit ihrer unveränderten Predict-Spur. Marker und
Abruf folgen regulär. Die Toleranz für die Summen bleibt $10^{-5}$.

Der Abstand einer Antwort ist der lineare Ausgabewert für die richtige
Klasse abzüglich des größten Ausgabewerts der beiden anderen Klassen.
Wir berechnen je Paar die Differenz dieses Abstands zwischen Credit
und Reverse, einmal für die geänderte Zuordnung und einmal im Mittel
für die drei übrigen Zuordnungen. Zusätzlich zählen wir Gewinne und
Verluste an korrekten Zielantworten gegenüber Reverse. Die Zielklasse
wird erst bei der Auswertung verwendet.

Wir berichten die mittlere Abstandsänderung, die Häufigkeit eines
positiven Unterschieds und den direkten paarweisen Vergleich Top
gegen Other. Gleichstände zählen halb. Die Abstände sind in Einheiten
des jeweiligen Lesekopfs angegeben. Es gibt keine nachträgliche
Erfolgsschwelle. Die Untersuchung einzelner Paare erfasst keine
Wechselwirkungen bei gleichzeitiger Änderung vieler Synapsen.
