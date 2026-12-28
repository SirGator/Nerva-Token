# Kann lokale Synaptogenese den frühen Verbfehler reduzieren?

Das [erste vollständige Satzmaß](direct-local-distribution.md) zeigt
eine Verwechslung zwischen zwei Zeitpunkten. Die bisherige Regel kann
alle 16 Plätze schon in den ersten 16 von 256 Durchgängen füllen.
Wir prüfen, ob eine Pause **zwischen neuen Kontakten** Zeit gibt,
vorhandene Kontakte zu korrigieren, bevor weitere Quellen hinzukommen.

## Entwicklung

Zu jedem der 21 Ausgänge sind 214 innere Quellen zulässig. Auswahl
und Gewichtsanpassung erfolgen ausschließlich durch die vorhandene
lokale Regel. Alle 256 Durchgänge verändern die Beträge und den
Grundstrom. Der erste Entwicklungstermin ist Durchgang eins. Danach
lassen wir alle 1, 2, 4, 8, 12 oder 16 Durchgänge einen weiteren
Kontakt pro Ausgang zu. Maximal 16 Kontakte. Bleibt ein Termin ohne
positive Evidenz, ist der nächste Termin wieder zulässig. Auch die
alte Referenz behält diese Möglichkeit. Keine Löschung.

Wir kreuzen den Abstand mit c aus 0,5 und 1 und dem lokalen Sollwert
a aus 0, 0,1, 0,25 und 0,5 für den Mittelwert. a = 0 reguliert
weiter die mittlere freie Aktivität gegen null. Das ist eine andere
Bedingung als ein deaktivierter Grundstrom. Feste Quellpolaritäten,
ein Eingangs- und ein Ausgangsneuron je Wort. Keine positionsabhängige
Regel. Die längeren Pausen ändern auch die Zahl der möglichen
Anpassungen eines spät gebildeten Kontakts.

Auf den Graphen 15721 bis 15725 mit zwei Zuordnungen verwenden wir
ausschließlich die 24 geübten Sätze. Die ganze Folge ab Tier soll
auch bei direkter stärkster Wahl stimmen. Wir zählen daher je Tier
und Zuordnung, ob die erste Wahl eines der drei geübten Modalverben
ist und bei fortlaufender Rückgabe Verb und Punkt folgen. Für die
24 geübten Anfänge prüfen wir zudem Verb und Punkt. Unter allen
Varianten mit mindestens 95 % richtigen Folgen der zweiten Art
bevorzugen wir die meisten richtigen Folgen der ersten Art, dann
die meisten richtigen der zweiten Art und die niedrigste mittlere
NLL über alle drei Übergänge. Ohne zulässige Variante entscheidet
zuerst die zweite, dann die erste Art. Danach bevorzugen wir
kleineren Abstand, kleineres c und kleineres a. Der gemeinsame
Temperaturfaktor für alle Messungen bleibt 0,09375. Keine Auswahl
nach den zurückgehaltenen Kombinationen.

## Bestätigung

15726 bis 15745, wieder beide Zuordnungen. Ab Tier gelten alle vier
Folgen. Die [gleichen Wahrscheinlichkeitsziele](direct-local-distribution-protocol.md)
bleiben bestehen. P ab Tier mindestens 0,70 und ab neuem Anfang 0,80.
Zusätzlich sollen mindestens 256 der 320 Fortsetzungen ab Tier bei
stärkstem Ausgang und 128 der 160 Paare ab unbekanntem Anfang stimmen.
Die Eingriffe mit fehlenden E, fehlenden I, vier I-Vertauschungen,
zufälliger Bildung, Grundstrom null und ohne neue Kurzzeitspuren
bleiben erhalten.

Zur Zuschreibung vergleichen wir alle drei gewählten Einstellungen
gekreuzt mit den alten Werten 1, 0,5 und 0,1, jeweils auf identischen
Starts. Für einen Vorteil des Abstands gegenüber Bildung in jedem Durchgang
bei gleichem c und a fordern wir 32 zusätzliche korrekte Sätze ab Tier,
mindestens 14 gewonnene Graphen und mindestens gleich viele gelöste
Paare ab unbekanntem Anfang. Bei ausgewähltem Abstand eins entfällt
dieser Vergleich. Der spezifische Vorteil der I-Quellen erfordert
wie zuvor 0,03 zusätzliche Wahrscheinlichkeit ab Tier und 14 Siege
gegenüber der mittleren Vertauschung. Wir zählen die Verbindungen und
protokollieren alle drei Verteilungen der gemessenen Sätze.
