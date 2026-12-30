# Geübte Satzumstellungen helfen bei einer einfachen Programmieraufgabe

Nach dem erweiterten Training gelingen **80 von 96 einfachen
Python-Ausdrücken** in allen vier Varianten. Im Ausgangslauf waren es
zwei. Bei einer neuen Bitte wie „Gib nur den Ausdruck in Python aus.“
gelingen noch 15 Aufgaben in beiden Anordnungen. Der gleichzeitige
Übertrag auf zusammengesetzte Namen bleibt aus. Keines der vier
[vorab gesetzten Ziele](dialog-assistant-variation-protocol.md) wird
erreicht. Das gute Einzelergebnis stammt aus einem sekundären Vergleich.

## Was geändert wurde

`all` ist der [bisherige gemeinsame Graph](dialog-assistant-joint.md).
`simple` tauscht in 192 Wortaufgaben und 384 einfachen Ausdrücken die
Anordnung der zwei Sätze. `extended` tut dies außerdem bei 384 Aufträgen
mit zusammengesetzten Namen. Es bleibt dieselbe Zahl von Übungsfragen.
Der Prüfer vergleicht pro Zeile die Häufigkeit der einzelnen
Eingabezeichen und die vollständige Zielantwort. Die Ausgangsgewichte
und die Reihenfolge der Inhalte bleiben gleich.

Jede der 96 Aufgaben eines Gebiets hat vier Testfassungen. Wir tauschen
entweder ein Wort, die Reihenfolge beider Sätze oder beides. In der
letzten Spalte muss zusätzlich die ganze Gruppe mit beiden
Inhaltsänderungen und den beiden verlangten Antworten gelingen.

| Aufgabe und Training | Original | Wortwechsel | Umstellung | Beide Eingriffe | Alle vier /96 | Alle 16 /24 |
|---|---:|---:|---:|---:|---:|---:|
| Wort, all | 74 | 71 | 19 | 18 | 11 | 0 |
| Wort, simple | 73 | 71 | 42 | 41 | 30 | 0 |
| Wort, extended | 67 | 67 | 49 | 45 | 29 | 0 |
| Ausdruck, all | 95 | 94 | 3 | 2 | 2 | 0 |
| Ausdruck, simple | 70 | 52 | 79 | 75 | 45 | 4 |
| Ausdruck, extended | 93 | 84 | 95 | 91 | 80 | 13 |
| Name mit Unterstrich, all | 8 | 6 | 0 | 0 | 0 | 0 |
| Name mit Unterstrich, simple | 3 | 5 | 4 | 2 | 0 | 0 |
| Name mit Unterstrich, extended | 3 | 5 | 8 | 7 | 0 | 0 |

`simple` verfehlt die 48 erforderlichen vierfach gelösten Aufgaben
bei beiden Hauptaufgaben und verliert 25 Treffer bei der ursprünglichen
Ausdrucksfrage. `extended` gewinnt gegenüber `simple` bei den
einfachen Ausdrücken 35 Vierergruppen. Die einzige Änderung im
Training betrifft dabei die **anderen** Ausdrücke mit zusammengesetzten
Namen. Ob dieser Zusammenhang bei weiteren Startwerten anhält, ist offen.

## Ein weiterer Wechsel der Bitte

Pro Zelle stehen die Treffer in der ursprünglichen Reihenfolge,
der Umstellung und der Schnittmenge, jeweils von 96. Die neue Bitte
zur Wortwahl lautet etwa „Gib nur das erste Wort zurück.“

| Training | Wort | Ausdruck | Name mit Unterstrich |
|---|---:|---:|---:|
| all | 32 / 0 / 0 | 1 / 1 / 0 | 2 / 0 / 0 |
| simple | 26 / 3 / 3 | 5 / 39 / 3 | 1 / 2 / 0 |
| extended | 44 / 16 / 9 | 21 / 63 / 15 | 1 / 6 / 0 |

Kein Graph löst bei diesen Bitten eine ganze Gruppe von vier
Inhaltsvarianten in beiden Anordnungen.

## Gesamtergebnis und Aufwand

Im [gemeinsamen Dialogtest](dialog-assistant-transfer-protocol.md)
liegen bei den geübten Fragen die ursprünglichen Formulierungen vor.
Ein Teil davon wird durch die Umstellungen im Training ersetzt.
Der bekannte Kontrolltest mit 60 Fragen dient nur der Regression.

| Graph | Übungsauswahl /832 | Neue Paare /768 | Neu formuliert /768 | Alle acht /192 | Neue Namen /288 | Text /64 | Kontrolle /60 |
|---|---:|---:|---:|---:|---:|---:|---:|
| [all](dialog-assistant/variation-all-17034.json.gz) | 410 | 374 | 141 | 1 | 40 | 0 | 2 |
| [simple](dialog-assistant/variation-simple-17034.json.gz) | 387 | 365 | 164 | 0 | 46 | 0 | 2 |
| [extended](dialog-assistant/variation-extended-17034.json.gz) | 397 | 374 | 172 | 0 | 43 | 0 | 1 |

Je 24 Epochen, 4.704 Updates, 9.278.208 Übergänge, 1.396.392
Zielereignisse. Am Ende je 1.508 Neuronen und 59.146 Synapsen.
Eine gemeinsame RTX 3060, Startwert 17034. Die Speichermessung der
GPU erfolgt stichprobenweise. Die Prüfzeiten umfassen die regulären
vier Messstände und die beiden zusätzlichen Auswertungen.

| Graph | Training s | CPU Training s | RSS KiB | GPU MiB | Prüfungen s | CPU Prüfungen s |
|---|---:|---:|---:|---:|---:|---:|
| all, wiederverwendet | 694,51 | 652,63 | 471.672 | 842 | 44,68 | 42,93 |
| simple | 710,86 | 657,00 | 474.032 | 906 | 34,31 | 31,59 |
| extended | 683,84 | 605,55 | 475.532 | 810 | 36,70 | 32,45 |

~~~sh
python3 -B docs/benchmarks/tools/dialog_assistant_variation.py \
    docs/benchmarks/dialog-assistant --data "$GERMANQUAD"
~~~
