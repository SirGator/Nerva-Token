# Vorabfestlegung zur Wirkung der Synapsenbildung

Im [Vergleich von 16 Profilen](dialog-words-plasticity-protocol.md)
blieb die vollständige Entwicklung bei kurzen Bindungen unter der
vorab festgelegten Effektgrenze. Die Kombination aus lokaler
Gewichtsänderung nach Oja und Bildung neuer Synapsen erreichte die
meisten vollständigen Achtergruppen. Diese Auswahl erfolgte nach der
Auswertung. Wir testen sie daher an 40 weiteren Startgraphen
16628 bis 16667. Die Aufgabe bleibt `A1B2?A` mit allen vier
Eigenschaftsbelegungen und beiden Fragen pro geordnetem Paar.

Wir verwenden 2160 Updates mit 24 Folgen, die erste Hälfte nur mit
verschiedenen Eigenschaften und die zweite mit allen Belegungen.
Das Netz hat wie zuvor 54 Zellen, zunächst 945 Kanten, zwei Takte
pro Zeichen und einen freien Takt vor der Antwort. Wir vergleichen
jeweils den festen Graphen, nur Oja, nur Synapsenbildung, beide
zusammen, Oja mit Pruning sowie alle drei gemeinsam. Keine Variante
bildet Relaiszellen. Die Zahl neuer Kanten ist Teil der Intervention.

Primär soll die zusätzliche Bildung von Synapsen **bei aktivem Oja**
am Ende mindestens 48 weitere vollständige neue Achtergruppen von
480 ergeben und in mindestens 24 Starts helfen. Als zusätzliche
Bedingung für Zuverlässigkeit werten wir wie zuvor mindestens 17/18
vollständige geübte und 8/12 neue Gruppen in 32 von 40 Starts.
Sekundär interessieren der Vergleich mit der festen Struktur, das
Zusammenspiel von Oja und Synapsenbildung und der Effekt bei aktivem
Pruning. Letzterer kann Hinweise geben, ob die absolute Zahl der
Verbindungen ausreicht, um den Unterschied zu erklären. Einen
Vergleich mit zufälliger zusätzlicher Verdrahtung ersetzt er nicht.
