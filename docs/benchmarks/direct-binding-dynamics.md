# Mehr kurze Pfade und lernbare Eigenrekurrenz

Bei Start 14701 erreicht ein Graph mit 1.000 Zellen, 32.000 Synapsen
und unterschiedlichen anfänglichen Zeitkonstanten den besten
Verbverlust und die meisten einzelnen Fortsetzungen. Nur in einer der
96 Szenen erzeugt er beide Fortsetzungen je nach Frage richtig.
Das [Auswahlkriterium](direct-binding-dynamics-protocol.md) priorisiert
diese Paare. Nach diesem Maß gewinnt der gleich große Graph mit
gemeinsamem Koeffizienten mit vier von 96. Die Grenze von 68 für
die Replikation verfehlen alle Varianten. Der Test bleibt zurückgehalten.

| Zellen | Kanten | Variante | Verb-NLL | Änderung | Beide ersten Laute | Vollständig | Beide vollständig |
|---:|---:|---|---:|---:|---:|---:|---:|
| 1.000 | 16.000 | [shared](direct-binding-period.md) | 0,8474 | 2 | 2 | 63 | 1 |
| 1.000 | 16.000 | local | 1,9749 | 13 | 0 | 1 | 0 |
| 1.000 | 16.000 | input | 1,4205 | 11 | 1 | 32 | 0 |
| 1.000 | 16.000 | core | 0,8389 | 5 | 2 | 59 | 2 |
| 1.000 | 16.000 | spread | 1,1715 | 4 | 3 | 48 | 2 |
| 474 | 16.000 | shared | 1,5066 | 12 | 2 | 39 | 2 |
| 474 | 16.000 | spread | 1,2971 | 8 | 2 | 42 | 2 |
| 1.000 | 32.000 | shared | 1,4686 | 12 | 4 | 39 | 4 |
| 1.000 | 32.000 | spread | 0,5887 | 4 | 1 | 77 | 1 |
| 474 | 32.000 | shared | 2,5766 | 28 | 0 | 2 | 0 |
| 474 | 32.000 | spread | 2,7523 | 63 | 0 | 0 | 0 |

Jede Zeile verwendet dieselben 192 unbekannten Validierungstexte
mit drei Schritten je Wort. Die NLL beider Verben in Nats setzt den
korrekten bisherigen Text voraus. Alle anderen Spalten verwenden
freie Fortsetzungen ab dem ersten Laut. Änderung zählt die 96
Nachfragepaare, bei denen der erste Laut wechselt. Beide ersten
Laute zählt davon nur die jeweils richtigen Entscheidungen. Die
letzten Spalten zählen vollständige einzelne Texte von 192 und
vollständige Paare von 96 einschließlich beider Verben und Endsymbol.

## Einordnung

Bei gleichem Anfangsverlust fallen die Ergebnisse der zwei
Parametrisierungen shared und local deutlich auseinander. Ein
eigenständiger Koeffizient je Zelle verändert bereits bei identischem
Start die spätere Optimierung. Das Ergebnis bei einem hohen
Anfangswert im Kern ist günstiger. Aus diesem Versuch lässt sich
keine optimale Gedächtnisdauer bestimmen. Die Änderung der
Eigenrekurrenz kann auch den Arbeitspunkt der Aktivierung verschieben.

Die letzte Zeile zeigt die größte Empfindlichkeit gegenüber dem
Ortswort, obwohl kein Fragepaar gelingt. Der [Vergleich von vier
Versionen derselben Szene](direct-binding-square.md) isoliert den
Anteil der Entscheidung, der gemeinsam von früherer Ortszuweisung und
späterer Nachfrage abhängt.

Die zehn zusätzlichen CPU-Läufe benötigen bei überlappender Laufzeit
insgesamt 3.817,75 Prozesslaufsekunden bei maximal 36.816 KiB RSS je
Prozess. Die Netzwerke und Inhalte der Referenz bleiben unverändert.

~~~bash
python3 -B docs/benchmarks/tools/direct_course.py --dynamics --report docs/benchmarks/direct-binding-dynamics
~~~

[Verläufe](direct-binding-dynamics/results.tsv) und
[Einzelantworten](direct-binding-dynamics/free.tsv)
