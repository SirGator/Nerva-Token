# H100 · Feste Eingabe und verteilte Ausgabe kombinieren

Wir wählen für diese Anschlussprobe eine feste Inputvariante
aus B, B-unit, C, D, E und F. Die Auswahl nutzt ausschließlich
Validierung bei 1.024 Updates und den drei gemeinsamen Seeds.
Zuerst betrachten wir Varianten mit einer mittleren Gesamt-NLL
höchstens 0,03 Nats je Ziel über A. Unter ihnen wählen wir die
höchste Zahl vollständiger Paare und bei Gleichstand die kleinste
mittlere NLL. Falls keine Variante in dieser Spanne liegt, wählen
wir die niedrigste mittlere NLL.

Mit der ausgewählten festen Eingabe trainieren wir die verteilte
Ausgabe C aus H99. Die 32 Auslesezellen und das feste Codebuch
mit Seed 99100 entsprechen H99 C. Wir trainieren nur die
Graphgewichte und gemeinsamen Zellparameter. Alle drei Läufe
haben 1.000 Zellen, vier Ticks je Eingabetoken und sehen je
90.112 reguläre Trainingsziele. Reihenfolge, Daten und Skalen
entsprechen den Kontrollen. Der Eingriff ändert ausschließlich
die Eingabetabelle und ihre Lernbarkeit gegenüber H99 C.

Wir vergleichen die Paarzahl, Verb-NLL und Gesamt-NLL mit
[H99 C](h99.md) und mit der gewählten festen Eingabe am
trainierbaren Kopf. Der Vergleich untersucht eine Kombination
fester Schnittstellen. Die Entwicklung eigener visueller und
sprachlicher Begriffe in einem gemeinsamen trainierten Netz
ist eine weiterführende Fragestellung.

Mit derselben ausgewählten Eingabe wiederholen wir außerdem
den H97-Paarverlust am bisherigen trainierbaren Kopf. Gewicht
16 und Temperatur 0,1 entsprechen H99. Die 1.024 Updates
enthalten wie in H99 90.112 reguläre Zielübergänge und 77.824
zusätzliche Präfixtokens. Die Referenz aus H99 verwendet
dasselbe Datenbudget und eine trainierbare Eingabe.
