# Welche Zellen tragen den Effekt des Reizabstands?

**In 77 von 98 Umkehrpaaren folgt die Rangfolge der Antworten unter
allen 16 Kombinationen von Zustandsgruppen den Eingabezellen.** Das
gilt nach dem ersten Vergleichsbuchstaben, wenn zwei stille Takte vom
Anfang hinter den ersten Namen wechseln. Nach dem zweiten Buchstaben
bleiben 26 solche Paare. Bei einem anderen Pausenort übernehmen in
einigen Fällen innere Neuronen diese Rolle.

## Biologischer Ausgangspunkt

In [Versuchen zu Pulsabständen im auditorischen Mittelhirn](https://pubmed.ncbi.nlm.nih.gov/12219094/)
reagieren bestimmte Zellen empfindlich auf die zeitliche Anordnung von
Pulsen. [Ableitungen zur Rolle von Erregung und Hemmung](https://pubmed.ncbi.nlm.nih.gov/18057196/)
motivieren die Frage, in welchen Zellen eine Änderung der Reaktion
zuerst messbar wird. NERVA hat hier eine eigene, wesentlich einfachere
Dynamik. Die Probe belegt keine Gleichheit der Mechanismen.

## Messung und Eingriff

Auf den 20 eingefrorenen [Vergleichsgraphen](dialog-words-distance.md)
verwenden wir die vier Eingaben `AB?AB`, `AB?BA`, `BA?AB`, `BA?BA` je
neuem Umkehrpaar. Die 120 Paare umfassen sechs pro Graph. Bei einer
Dauer von n Takten läuft Zweig A vor dem ersten Reiz n Takte ohne
Eingabe. In B liegt dieselbe Pause vor oder nach `?`. Die Gesamtzeit,
die fünf Zeichen und die zwei abschließenden stillen Takte stimmen überein.
Die [Rangfolge](dialog-words-delay-scores.md) bezieht sich nur auf die
Differenz der beiden Zahlneuronen. Bei zwei zusätzlichen Takten sind
selbst im Vergleichszweig A **null vollständige Namen** richtig.
Eine umgekehrte Rangfolge zu reparieren genügt also für die Aufgabe nicht.

An drei Schnitten tauschen wir zwischen A und B getrennt den Zustand
der Eingabe-, Innen- und Ausgabezellen sowie den Rest einschließlich der
synaptischen Spuren. Jeder Schnitt wird separat vom Anfang her simuliert.
»Wechsel« verlangt, dass der Tausch einer Gruppe allein in beiden
Richtungen die strikte Rangfolge aller vier Vergleiche umkehrt.
»Stets« erfordert die entsprechende Rangfolge unter jeder der 16
Gruppenkombinationen. Ausgewertet werden nur Paare, bei denen A vorher
richtig trennt und B vollständig umgekehrt. Die Auswahl ist daher
diagnostisch und keine allgemeine Erfolgsquote.

| Pause in B | Schnitt | Geeignet /120 | Eingabe Wechsel | Eingabe stets | Innen Wechsel | Innen stets |
|---|---|---:|---:|---:|---:|---:|
| 2 vor `?` | Vor Vergleich | 98 | 63 | 62 | 0 | 0 |
| 2 vor `?` | Nach Buchstabe 1 | 98 | 77 | 77 | 0 | 0 |
| 2 vor `?` | Nach Buchstabe 2 | 98 | 26 | 26 | 0 | 0 |
| 2 nach `?` | Vor Vergleich | 99 | 49 | 49 | 0 | 0 |
| 2 nach `?` | Nach Buchstabe 1 | 99 | 51 | 50 | 0 | 0 |
| 2 nach `?` | Nach Buchstabe 2 | 99 | 0 | 0 | 0 | 0 |
| 1 nach `?` | Vor Vergleich | 101 | 0 | 0 | 4 | 4 |
| 1 nach `?` | Nach Buchstabe 1 | 101 | 25 | 25 | 0 | 0 |
| 1 nach `?` | Nach Buchstabe 2 | 101 | 0 | 0 | 36 | 33 |

Keine Zeile zeigt einen beidseitigen Wechsel allein mit der Ausgabe
oder dem verbliebenen Zustand. Wo keine einzelne Gruppe genügt,
bleiben gemeinsame Effekte möglich. Die getauschten Zustände müssen
im regulären Betrieb nicht als solche erreichbar sein.

## Reihenfolge der messbaren Effekte

Je Zelle bilden wir aus den vier Aktivitäten $G=(a-b-c+d)/4$.
Bis einschließlich `?` bleibt $G$ exakt null. Bei zwei Takten vor
`?` liegt für alle 120 Paare erstmals nach dem ersten
Vergleichsbuchstaben mindestens ein Betrag über $10^{-6}$ in der
Eingabe, nach dem zweiten im Inneren und einen Takt später in der
Ausgabe. Das Skalarprodukt der beiden G-Vektoren der Eingabezellen
ist nach dem zweiten Vergleichsbuchstaben 114-mal negativ.
Dieser Wert misst unterschiedliche Richtungen der Wechselwirkung.
Die Wirkung auf die Entscheidung erfordert den gesonderten Tauschversuch.

## Reproduktion

21.600 Zustandsvektoren mit 54 Neuronen und 138.240 Vergleiche mit
allen elf Logits. Endpunkte der Eingriffe stimmen exakt mit den
[unabhängigen Messungen](dialog-words-delay-scores.md) überein. Für jede
Beobachtung des Endzustands prüfen wir außerdem die Übereinstimmung
der Gewinner und die gemeinsame positive Skalierung der Aktivitäten
zu den Logits innerhalb numerischer Toleranz. 1,59 und 6,20 CPU-s,
maximal 46.980 und 47.364 KiB RSS je Prozess.

~~~sh
cd docs/benchmarks
python3 -B tools/dialog_word_delay_cells.py dialog-words/delay-cells.json.gz
python3 -B -m unittest discover -s tools -p 'test_dialog_word_delay_cells.py'
~~~

[Programm](tools/dialog_word_delay_cells.py) · [Messwerte](dialog-words/delay-cells.json.gz) ·
[Messbefehle und Masken](../neural-dialog.md#zellgruppen-im-gegenversuch)
