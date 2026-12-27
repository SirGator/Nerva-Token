# H107 · Ruheangleichung und Sprachqualität

Auf synthetischen Geschichten senkt die Ruheangleichung den
mittleren Testverlust von **4,107 auf 3,928 Nats**. Alle drei
Initialisierungen erfüllen das vorab festgelegte
Verbesserungskriterium. Auf natürlicher Prosa steigt der Verlust
von **4,537 auf 4,579 Nats**. Auf kontextabhängige Tierverben
liefert die reine Ruheangleichung weiterhin null Treffer.

[Vorabplan und explorative Ergänzung](h107-language-protocol.md) ·
[Rohdaten](h107-language.tsv) · [Lern- und Auswertungsprogramm](../../examples/neural_training.rs)

## Gleiche Daten und gleiche neuronale Schnittstelle

Alle Vergleiche verwenden feste direkte Tokenports, 1.000 Zellen,
16.000 Kanten sowie die Daten und die drei Seeds aus H101.
Beide Hauptbedingungen sehen je 90.112 nächste Tokens und rechnen
jeweils einen vier Ticks langen stillen Strom pro Update. Beim
Training wird die Streuung der Ruhelogits mit dem angegebenen
Faktor gewichtet. Die Test-NLL bezieht sich in allen Bedingungen
auf ungewichtete nächste Tokens. Die Tokenwahl verwendet die
direkten Logits des Netzes.

| Korpus | Ruhegewicht | Test-NLL | Rohe Treffer / 4.224 | Ausgaben des häufigsten Tokens / 4.224 | Tierverben / 192 | Vollständige Tierpaare / 96 |
|---|---:|---:|---:|---:|---:|---:|
| Geschichten | 0 | 4,10706 | 768 | 4.224 | 0 | 0 |
| Geschichten | 16 | 3,92846 | 889 | 3.667 | 0 | 0 |
| Prosa | 0 | 4,53676 | 132 | 4.221 | — | — |
| Prosa | 16 | 4,57898 | 136 | 3.927 | — | — |

Die drei Story-Gewinne betragen 0,058, 0,221 und 0,258 Nats.
Die Prosa-NLL steigt in allen drei Seeds um 0,041 bis 0,044 Nats.
Im einzelnen Prosa-Testausschnitt erreicht die historische
[Häufigkeitsreferenz aus H101](h101-training.md) 4,53313 Nats
je Testziel. Beide neuronalen Prosa-Läufe liegen darüber.
Die verringerte Dominanz eines Tokens zeigt sich somit klarer
als eine bessere Auswahl aus dem Satzkontext.

## Explorativ mehr Lernsignal für Tierverben

Je Trainingsepisode erhält ausschließlich die markierte
Tierverbposition das 64-fache Gewicht. Das Modell verarbeitet
weiterhin alle Eingabetokens. Der Test verwendet die rohen
Logits und dieselben Testfolgen wie der Hauptlauf.

| Ruhegewicht | Test-NLL | Rohe Treffer / 4.224 | Tierverben / 192 | Vollständige Tierpaare / 96 |
|---|---:|---:|---:|---:|
| 0 | 5,11060 | 116 | 27 | 0 |
| 16 | 5,04175 | 95 | 25 | 0 |

Die stärkere Aufsicht erhöht einzelne Verbtreffer. Bei gemeinsam
vorgegebenem Satzrahmen trifft das Netz weiterhin in keinem der
96 kontrollierten Paare beide unterschiedlichen Verben. Bei
freier Fortsetzung stimmen die beiden Verben in 3 beziehungsweise
2 Paaren. In jeder der vier Story-Bedingungen gibt es keine
vollständig exakte freie Geschichte. Das vorab formulierte
Kriterium für kontextabhängige Wortwahl bleibt verfehlt.

[H107 auf bereits entwickelten Pfaden](h107-token.md) liefert
eine andere Ausgangslage. Dort bleibt bei passender Ruheangleichung
die richtige Reihenfolge aller 192 Reizantworten nach Training
erhalten. Im Sprachtest mit dem ursprünglichen Zufallsgraphen
bleibt die Repräsentation des verbbestimmenden Kontexts eine
eigenständige Frage.

## Reproduktion

Die 18 CPU-Läufe enthalten je 360.448 Vorwärtsticks für Trainingstokens
und 4.096 für die zusätzliche Stille. Auf dem Ryzen 9 7900X lagen
die gemessenen Laufzeiten je Prozess bei rund 66–103 Sekunden
einschließlich Auswertung. Der größte Prozess-RSS betrug
28.188 KiB. Die Rohdaten führen Trainingszeit, Gesamtlaufzeit und
maximalen Prozessspeicher getrennt auf. Der Reproduktionsvergleich
verwendet alle inhaltlichen Spalten.

~~~bash
bash docs/benchmarks/tools/h107_language_reproduce.sh
~~~

Die erwarteten Buchdateien und ihre Hashes stehen im
[Reproduktionsskript](tools/h107_language_reproduce.sh).
`H107_CORPUS` kann auf den lokalen Buchordner zeigen.
