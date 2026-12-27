# Wo schnelle und langsame Zellen sitzen

Der gemeinsame trainierbare Faktor ist in diesem Versuch die beste
Einstellung. Er erreicht in der Validierung bei Geschichten in allen
drei Starts 32 von 32 korrekten Paaren, sowohl frei als auch mit
vorgegebenem Satz. Bei Prosa erzielt er den niedrigsten mittleren
Verlust. Die einzelnen Zellfaktoren reagieren bei gleicher Lernrate
wesentlich weniger auf das Training.

[Protokoll](direct-timescales-protocol.md) · [Messwerte](direct-timescales.tsv) ·
[Freie Ausgaben](direct-timescales-free.tsv)

| Profil | Geschichten NLL | Verbpaare mit Vorgabe / 96 | Gültige freie Paare / 96 | Gültige Zwischensätze je Start | Bücher NLL | Buchtreffer / 4.224 |
|---|---:|---:|---:|---|---:|---:|
| shared | 0,6866 | 96 | 96 | 3, 3, 3 | 3,7318 | 707 |
| local | 1,0812 | 1 | 0 | 2, 2, 1 | 3,7465 | 711 |
| mid | 0,7392 | 29 | 51 | 2, 3, 2 | 4,5726 | 159 |
| mixed | 0,8457 | 26 | 31 | 3, 2, 2 | 4,6673 | 161 |
| fast-ports | 0,7335 | 79 | 87 | 3, 3, 2 | 4,6085 | 151 |
| slow-ports | 1,4270 | 22 | 12 | 0, 2, 1 | 4,5477 | 160 |

**Lage der Zeitskalen.** Die vier letzten Einstellungen beginnen mit
einem mittleren Faktor von 0,6. Schnellere Ports und ein langsameres
Inneres liefern bei Geschichten in jedem Start mehr gültige Paare
als die umgekehrte Reihenfolge. Die Verteilungen unterscheiden sich
auch in ihren Werten innerhalb der Regionen. Diese Messung isoliert
keine einzelne Ursache wie Eingaberückstände oder Ausgabeträgheit.

**Training.** Bei shared steigt der Faktor von 0,3 bei den Geschichten
im Mittel auf 0,709 und fällt bei den Büchern auf 0,280. Bei local
liegen die drei Regionsmittel der Geschichten bei 0,308, 0,329 und
0,310, bei Büchern jeweils zwischen 0,298 und 0,301. Wer die
Parameter aufteilt, verändert auch die Größenordnung ihrer Gradienten.
Ein Vergleich mit angepasstem Optimierer oder mit gemeinsamem Faktor
und lokalen Abweichungen bleibt offen.

**Geltungsbereich.** Kein Profil erfüllt die Auswahlregel für einen
unabhängigen Test. Bei 96 gültigen freien Paaren der Referenz ist die
vorab geforderte Steigerung um fünf Paare unerreichbar. Der Vergleich
dokumentiert daher hier vor allem Verschlechterungen. Für jedes
Modell wurden dieselben 64 Validierungsfolgen je Korpus verwendet.
Die Prosa-NLL dieses Versuchs ist wegen der unterschiedlichen
Bücher nicht direkt mit der [Test-NLL](direct-data.md) vergleichbar.

Die 36 Laufzeiten im Training summieren sich auf 3.607,93 Sekunden.
Der höchste Speicher pro Prozess lag bei 28.464 KiB RSS. Die
Laufzeiten hängen von der jeweiligen Rechnerbelegung ab. Die Prüfung
vergleicht alle Resultate außer Laufzeiten und RSS, einschließlich
der freien Ausgaben und der Zellstatistik.

```bash
d=docs/benchmarks
python3 -B "$d/tools/direct_signal.py" --timescales --jobs 10 \
  --archive "$d/direct-timescales.tsv" --free-archive "$d/direct-timescales-free.tsv"
python3 -B "$d/tools/direct_timescales.py"
```
