# Wie stark verknüpft NERVA das jüngste Token mit seiner Vorgeschichte?

Auf den drei Validierungsbüchern steigt der mittlere Verlust um
**0,00013 Nats pro Ziel**, wenn nur der additive Teil der Ausgaben
verwendet wird. Die [vorab gewählte Schwelle](direct-interaction-protocol.md)
beträgt 0,02 Nats in jedem Modell. Im dritten Modell sinkt der Verlust
sogar minimal. Beim Trigramm ergibt derselbe Eingriff einen Mehrverlust
von **0,26718 Nats**.

## Beobachtungen an den echten Textübergängen

| Modell | NLL | Additive NLL | Treffer vorher / nachher | Andere Top-1 | Anteil gemeinsamer Variation |
|---|---:|---:|---:|---:|---:|
| NERVA 14804 | 3,247630 | 3,247978 | 409 / 408 | 19 | 0,00558 % |
| NERVA 14805 | 3,246358 | 3,246467 | 414 / 418 | 23 | 0,00588 % |
| NERVA 14806 | 3,247823 | 3,247756 | 409 / 411 | 20 | 0,00567 % |
| Unigramm | 4,509444 | 4,509444 | 104 / 104 | 0 | nicht definiert |
| Bigramm | 3,385688 | 3,385688 | 316 / 316 | 0 | 0 % |
| Trigramm | 2,882650 | 3,149827 | 581 / 422 | 1.300 | 5,56939 % |
| Viergramm | 2,779820 | 3,051890 | 698 / 483 | 1.353 | 6,94937 % |

Jede Zeile enthält 2.304 Ziele aus denselben Textstellen. Die drei
[gespeicherten NERVA-Modelle](direct-library.md) verwenden 526 Neuronen
und 32.000 Synapsen. Zwischen dem letzten und den früheren Tokens kann
eine zeitliche Abhängigkeit bestehen, selbst wenn ihre Einflüsse auf die
Logits rein additiv sind. Der [Verlaufstausch](direct-history.md) zeigt
eine deutliche Wirkung der vorletzten Eingabe. In dieser Messung ändert
sich jedoch nur bei 62 von 6.912 Entscheidungen das wahrscheinlichste Folgetoken,
wenn wir den gemeinsamen Effekt rechnerisch entfernen. Ohne neue
synaptische Spuren sind es 66.

Der Anteil in der letzten Spalte misst die quadrierte Abweichung vom
additiven Teil relativ zur quadrierten Abweichung vom Gesamtmittel.
Dafür werden **alle** 18.432 Kombinationen je Modell einschließlich
künstlich gekreuzter Eingaben benötigt. Zuvor entfernen wir den
gemeinsamen Logitversatz je Beobachtung. Die NLL und die Treffer
beziehen sich nur auf die natürlichen Kombinationen. Das Unigramm hat
keine Variation zwischen den Kontexten. Das Bigramm hängt nur vom
jüngsten Token ab.

[Lean](https://github.com/SirGator/NERVA_Math/blob/main/src/NERVA/Dynamics/Projection.lean)
beweist für vollständig besetzte, gleich gewichtete Tabellen den Erhalt
beider Randmittel, die orthogonale Zerlegung und die Eindeutigkeit der
additiven Näherung im quadratischen Fehler. Die Abweichungen der
numerisch geprüften Identitäten liegen unter 10⁻¹⁰. Für die NLL der
natürlichen Paare gibt es daraus keine entsprechende Garantie.

Die Projektion dient allein der Auswertung. Für die Generierung benötigt
das Modell weder weitere Vergleichstexte noch eine zusätzliche Matrix.
Die Messung begrenzt die Aussage auf diese Graphen und Präfixgruppen.
Weder die Ursache der kleinen Wechselwirkung noch die Wirkung einer
beliebigen Verstärkung ist dadurch geklärt. Im
[nächsten Versuch](direct-drive-protocol.md) werden Reizstärke,
Schrittzahl und Temperatur getrennt variiert.

## Reproduktion

Die sieben CPU-Prozesse benötigten zusammen 2.196,09 s und bis zu
50.128 KiB RSS je Prozess. `MODELS` enthält die drei Dateien
`interleaved-14804.nvt` bis `interleaved-14806.nvt` der Bücherstudie.

[Alle Messungen](direct-interaction/results.tsv) ·
[Zusammenfassung mit Schreibkontrolle](direct-interaction/summary.tsv)

~~~bash
python3 -B docs/benchmarks/tools/direct_interaction.py --report docs/benchmarks/direct-interaction
python3 -B docs/benchmarks/tools/direct_interaction.py --models "$MODELS" --jobs 3
~~~

## Gemeinsame Vorgeschichten einmal ausführen

Für jede vollständige Zeile der gekreuzten Tabelle sichern wir den
Zustand vor dem letzten Token. Jeder der acht Reize wird vom selben
Punkt derselben Sitzung aus ausgewertet. Das erfasst auch die
synaptischen Spuren. Der Prüfstand hält nur einen vorübergehenden
Vergleichspunkt. Die normale Generation braucht keinen solchen Punkt.

Auf den drei eingefrorenen Graphen, jeweils mit und ohne Schreiben,
stimmen alle 14.929.920 Ausgabewerte bitgenau mit einem erneuten
Durchlauf ab dem Anfang überein. Alle aggregierten Werte einschließlich
der Projektion stimmen zusätzlich mit der veröffentlichten Tabelle
überein. Die sechs CPU-Prozesse benötigten ursprünglich zusammen
2.195,00 s, mit wiederverwendeter Vorgeschichte 320,52 s. Die separaten
Gleichheitsprüfungen, die beide Wege ausführen, benötigten 2.379,60 s.
Der höchste Prozessspeicher über die zwölf neuen Prozesse lag bei
52.780 KiB. Die Zeitwerte wurden unter wechselnder Rechnerlast gemessen,
ohne den getrennten Zählmodellvergleich.

[Laufzeiten und Prüfsummen](direct-branches.tsv)

~~~bash
python3 -B docs/benchmarks/tools/direct_branches.py --report docs/benchmarks/direct-branches.tsv
python3 -B docs/benchmarks/tools/direct_branches.py --models "$MODELS" --jobs 3
~~~
