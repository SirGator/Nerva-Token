# Die Zeit zwischen Sitzungsbeginn und erstem Reiz

**Von 537 gelösten Paaren bleiben 15 erhalten, wenn das Netz vor dem
ersten Zeichen einen einzigen Takt ohne Eingabe durchläuft.** 30 weitere
Paare gelingen erst nach diesem Eingriff. Nur eines der 1.920 geprüften
Paare gelingt durchgehend bei allen neun Vorlaufzeiten. Kein Viererblock
bleibt durchgehend richtig.

## Gleicher Text, gleiche Reizabstände

Wir laden die [40 trainierten Graphen](dialog-words-suffix-check.md)
erneut, mit und ohne gezielte Übung am Ende. Die Silben kommen nach
demselben Muster und Abstand. Gegenüber dem regulären Ablauf kommt allein
vor `Ein` eine variable Stille hinzu. Währenddessen läuft die gewöhnliche
Zell- und Synapsendynamik. Eine zweite Kontrolle verlegt denselben
zusätzlichen Takt an fünf Stellen im Text. Diese Messung prüft die
[Empfindlichkeit gegenüber dem Takt](dialog-words-rhythm.md) näher.

24 Paare neuer Namen je Start, Rabe oder Wolf, unveränderte Frage,
passende und vertauschte Definition. Beide ersten Ausgabezeichen
müssen richtig sein. Ein Viererblock verlangt zusätzlich die umgekehrte
Frage mit beiden Definitionen. Geprüft werden ausschließlich `2`, `4`
oder `?` als erstes Zeichen bei freier Wahl aus allen 67 Ausgängen.

| Position des zusätzlichen Takts | Spät, Paare /1.920 | Davon schon ohne Stille gelöst | Spät, Viererblöcke /960 | Gemischt, Paare /1.920 |
|---|---:|---:|---:|---:|
| kein Zusatztakt | 537 | 537 | 251 | 0 |
| vor `Ein` | 45 | 15 | 0 | 23 |
| nach `Ein` | 44 | 15 | 0 | 22 |
| nach Leerzeichen | 46 | 15 | 0 | 22 |
| nach erster Silbe | 41 | 10 | 0 | 15 |
| nach zweiter Silbe | 346 | 314 | 100 | 15 |
| nach dem ganzen Namen | 405 | 396 | 170 | 0 |

Mit Stille vor `Ein` und mit Stille nach der ersten Silbe sind 3.695
von 3.840 ersten Ausgaben der spät trainierten Netze identisch. Bei
zwei, drei, vier, acht, 16, 32 oder 64 Takten vor dem Text ergeben sich
in derselben Reihenfolge 16, 6, 3, 5, 4, 3 und 6 gelöste Paare. Die
vier mit dem früheren Versuch gemeinsamen Verläufe reproduzieren pro
Frage sowohl die Entscheidung als auch den gemessenen Aktivitätsabstand.
Die Empfindlichkeit reicht damit bis zum Beginn einer unabhängigen
Sitzung. Sie kann auch bei unverändertem Tempo des Textes auftreten.

## Wie sich das Vorzeichen einer Zeitdifferenz umkehrt

Die sechs Eingabeneuronen der kleingeschriebenen Silben haben in
diesen Graphen keine eingehenden Synapsen. Vor der ersten Endsilbe
liegen drei Takte für `Ein`, das Leerzeichen und die erste Silbe.
Für jedes dieser sechs Neuronen messen wir den Zustand nach `3+n`
Takten ohne eigenen Reiz, einem Reiz `P` und einem freien Takt `Q`
in beiden Reihenfolgen. Der Vergleich benutzt denselben Endzeitpunkt.
Mit `s` als Zustand vor diesen zwei Takten gilt die Identität

~~~
Q(P(s)) − P(Q(s)) = [P(s) − P(Q(s))] + [Q(P(s)) − P(s)]
                      vor dem Reiz         nach dem Reiz
~~~

Die Zwischenmessung `P(s)` stammt aus einer zweiten Ausführung mit
einem Takt weniger und dem Reiz ganz am Ende. Der zweite Term ist
in **allen 2.160 Fällen negativ**. Dennoch kann der frühe Reiz am
gemeinsamen Endzeitpunkt eine höhere Aktivität ergeben.

| Vorlauf n | Spät, früher Reiz stärker /120 | Gemischt, früher Reiz stärker /120 | Spät, Median Betrag vor dem Reiz | Spät, Median Betrag nach dem Reiz |
|---:|---:|---:|---:|---:|
| 0 | 40 | 8 | 0,01274 | 0,03188 |
| 1 | 40 | 8 | 0,00684 | 0,03191 |
| 4 | 31 | 7 | 0,00079 | 0,03583 |
| 8 | 3 | 0 | 0,000036 | 0,04049 |
| 16 | 1 | 0 | 0,000000060 | 0,04251 |
| 32 und 64, jeweils | 0 | 0 | 0 | 0,04255 |

Keines der 240 Neuronen wechselt bei einem einzigen Zusatztakt das
Vorzeichen. Die Paarleistung bricht bereits dann ein. Die Richtung der
Zelldifferenz allein erklärt diesen Leistungseinbruch also nicht.
[Ein früherer Zustandsaustausch](dialog-words-clock-transfer.md)
prüft den Beitrag ganzer Zellgruppen. Hier können sich zusätzlich alle
anderen Zustände in der Vorlaufzeit ändern.

[Lean](https://github.com/SirGator/NERVA_Math/blob/38c7366/src/NERVA/Dynamics/QuietOnset.lean)
beweist die Zerlegung und die Vorzeichenbedingung. Für einen Ruheverlauf
`s(n+1) = Q(s(n))`, dessen aufeinanderfolgende Abstände um einen
Faktor höchstens `k` schrumpfen, folgt unter einer Lipschitzschranke
`L` für `P` entlang dieses Verlaufs die Schranke
`L kⁿ |s(1) − s(0)|` für den Betrag des ersten Terms. Die
Zusatzannahmen gelten im Satz explizit. Ihre Gültigkeit für jeden
trainierten Graphen folgt aus dieser endlichen Stichprobe nicht.

## Nachprüfung

~~~sh
cd docs/benchmarks
python3 -B tools/dialog_word_onset.py dialog-words/{suffix-check,suffix-check-onset}.json.gz \
  --rhythm dialog-words/rhythm.json.gz
python3 -B tools/dialog_word_baseline.py dialog-words/{suffix-check,suffix-check-baseline}.json.gz
~~~

Eine Neumessung benötigt jeweils einen freien zweiten Archivnamen
und `--binary PROGRAMM --root TRAININGSORDNER`. Die erste Messung
umfasst 107.520 Entscheidungen und benötigte 134,96 CPU-s bei
höchstens 110.372 KiB RSS je Prozess. Die 560 Zellmessungen benötigten
2,52 CPU-s bei höchstens 109.528 KiB. Explorative Messung an
denselben Netzen, ohne zusätzliche Optimierung.
