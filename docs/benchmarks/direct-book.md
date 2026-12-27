# Höhere Lernrate auf natürlicher Prosa

Bei gleichem Graphen, 2.048 verschiedenen Trainingspassagen und
90.112 Trainingszielen sinkt die NLL auf einem neuen Testabschnitt
von **3,8480 auf 3,7284**. Die einzige Änderung der ausgewählten
Konfiguration ist die Verdopplung der Lernrate. Der Effekt ist in
allen drei Starts positiv. Das einfache Bigramm bleibt bei der NLL
um 0,1678 Nats vorn.

[Versuchsplan](direct-book-protocol.md) · [Suche](direct-book-validation.tsv) ·
[Bestätigung](direct-book-test.tsv) · [Kontrollen](direct-book-frequencies.tsv)

## Auswahl und Bestätigung

Die niedrigste NLL im Validierungsbuch nach 1.024 Updates liegt
bei 3,5274 mit Gewichtsfaktor 3, Temperatur 0,02 und Lernrate 0,008.
Die frühere Einstellung 3 / 0,02 / 0,004 erreicht hier 3,7252.
Bei der Bestätigung verwenden wir drei neue Starts und einen neuen
Abschnitt aus demselben Testbuch. Vorhersagen des jeweils nächsten
Tokens erhalten die tatsächlichen bisherigen Tokens innerhalb der
23-Token-Folge.

| Lernrate | NLL Start 13802 | NLL Start 13803 | NLL Start 13804 | NLL im Mittel | Treffer |
|---|---:|---:|---:|---:|---:|
| 0,004 | 3,8776 | 3,8252 | 3,8411 | 3,8480 | 4.943 / 33.792 |
| 0,008 | 3,7292 | 3,7135 | 3,7426 | 3,7284 | 5.090 / 33.792 |
| Bigramm | — | — | — | 3,5606 | 1.565 / 11.264 |
| Unigramm | — | — | — | 4,5284 | 451 / 11.264 |

Mit der gewählten Einstellung liegt die Trefferquote bei 15,06 %
gegenüber 13,89 % für das Bigramm. Die Häufigkeitskontrolle ist
deterministisch. Die drei Netzstarts nutzen dieselben 11.264 Ziele.
Für 0,008 liegt die NLL nach Abschalten neuer temporärer
Synapsenspuren im Mittel bei 3,7283. Das spricht für einen kleinen
Effekt auf den Gesamtverlust dieser kurzen Texte. Über einzelne
lange Abhängigkeiten oder längere freie Textgenerierung kann dieser
Versuch keine Aussage treffen.

## Aufwand und Wiederholung

Die Trainingszeiten summieren sich für die 36 Suchläufe auf
3.199,53 Sekunden und für die sechs Bestätigungen auf 540,46 Sekunden.
Der maximale Speicher eines Prozesses liegt bei 28.460 und 28.572
KiB RSS. Die Gegenüberstellung ist auf den Datenumfang bezogen.
Die Suche kostet zusätzliche Rechenzeit. Bei anderen Graphen,
Startverteilungen, Trainingsdauern oder Büchern kann die beste
Lernrate abweichen.

```bash
d=docs/benchmarks
python3 -B "$d/tools/direct_signal.py" --prose-search --jobs 10 --archive "$d/direct-book-validation.tsv"
python3 -B "$d/tools/direct_signal.py" --prose-confirm "$d/direct-book-validation.tsv" \
  --jobs 6 --archive "$d/direct-book-test.tsv"
target/release/examples/neural_signal --book-frequencies ../../Messungen/token-text/gutenberg-prose \
  | diff -u "$d/direct-book-frequencies.tsv" -
```
