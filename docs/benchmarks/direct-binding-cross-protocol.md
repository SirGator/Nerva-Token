# Wo scheitert die Zuordnung zweier Tiere zu ihren Orten?

Die [erste Aufteilung](direct-binding-protocol.md) koppelt jede
Paarung von Tiergruppen an vier der 16 Zwischensätze. Nach vier
Durchgängen hat der Graph dieselben 1.536 Geschichten viermal gesehen.
Die erste Kontrolle verteilt die 6.144 Folgen auf alle 16 bisherigen
Satzrahmen. Jede Tierpaarung kommt dann mit jedem Rahmen und jeder
Kombination der beiden Reihenfolgen genau einmal vor. Die Zuordnungen
von Tor und Bach sowie beide Verben bleiben ausgeglichen.

Wir bleiben in der Entwicklung bei Start 14701, Gewicht 8 für die
beiden Verben, 1.536 Updates mit je vier Geschichten und den bisherigen
Phasengrenzen. Die ersten fünf Veränderungen verwenden je 190.464
Zielübergänge. Alle Vergleiche laufen auf der CPU. Wir verwenden die
ursprüngliche Validierung und halten die Testpaare weiterhin zurück.

| Versuchsbedingung | Reihenfolge beim Lernen | Unterschied zur vollständigen Kreuzung |
|---|---|---|
| random | gemischt | ursprüngliche vierfache Wiederholung |
| crossed | gemischt | alle 6.144 Folgen genau einmal |
| orders | zusammen | vier Reihenfolgen derselben beiden Tiere im selben Satzrahmen bilden ein Mini-Batch |
| input | gemischt | erstes Tier immer am Tor, übrige Folgen jeweils zweimal |
| query | gemischt | erste Nachfrage immer nach dem Tor, übrige Folgen jeweils zweimal |
| fixed | gemischt | Beginn und erste Nachfrage am Tor, übrige Folgen jeweils viermal |
| short | gemischt | wie crossed ohne den sechs Wörter langen Zwischensatz |

Bei input, query und fixed werten wir zusätzlich nur die im Training
zugelassenen Reihenfolgen aus. Hier gehen weniger unterschiedliche
Folgen und zugleich weniger geforderte Vertauschungen in das Training
ein. Die drei Kontrollen dienen der Ursachenanalyse. Bei short entfallen
36.864 Zielübergänge. In einer eigenen verkürzten Auswertung bleiben
die Tierpaare neu. Die Kombinationen der beiden einleitenden Verben
können bereits bekannt sein. Der vollständige Verlauf bleibt die
entscheidende Qualitätsmessung.

Als Erfolg zählt weiterhin eine vollständig richtige freie Fortsetzung
bei beiden Nachfragen aus demselben Anfang, mindestens 68 von 96 Paaren.
Wir untersuchen daneben, ob das erste und das zweite ausgegebene Verb
zum jeweils abgefragten oder zum anderen Tier gehören. Das hilft,
eine vertauschte Zuordnung von einer verlorenen Tierinformation zu
unterscheiden. Die Entwicklung wird separat nach Eingabe- und
Abfragereihenfolge ausgewertet.

[Messungen und Auswertung](direct-binding-cross.md)
