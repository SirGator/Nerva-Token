# Falscher Zeitpunkt oder umgekehrte Entscheidung?

Nach der ganzen Frage bewirkt **ein** weiterer Takt, dass in allen
2.880 Fällen der Punkt gewinnt. Trotzdem setzen die Zahlneuronen bei
229 von 240 Namen die passende Frage an die erste Stelle. Bei **zwei**
Takten zwischen Name und Fragezeichen gelingt das nur dreimal. Bei 112
von 120 Umkehrpaaren haben sogar beide falschen Vergleiche einen höheren
Wert als beide richtigen.

## Drei getrennte Prüfungen

Wir verwenden die [eingefrorenen Graphen](dialog-words-distance.md).
Für jede Frage ist $s=z_1-z_2$ die Differenz der Logits der Zahlneuronen.
Die freie Ausgabe bleibt unverändert. Keine Schwelle und keine
Rangkorrektur fließen in die Generierung zurück.

* Pro erstem Namen zählen wir, ob bei allen zwölf Fragen das richtige
  Ausgabeneuron gewinnt, ob jeweils das Vorzeichen von $s$ stimmt, und
  ob $s$ bei der passenden Frage strikt größer als bei allen elf anderen ist.
* Pro ungeordnetem Umkehrpaar prüfen wir `AB?AB`, `AB?BA`, `BA?AB`,
  `BA?BA`. In dieser Reihenfolge heißen die vier Werte $a,b,c,d$.
  »Getrennt« bedeutet $\min(a,d)>\max(b,c)$, »umgekehrt« bedeutet
  $\max(a,d)<\min(b,c)$. Bei Überlappung bleibt beides falsch.
* Die Wechselwirkung $G=(a-b-c+d)/4$ blendet additive Beiträge des
  ersten Namens und der Frage aus. Ein positives $G$ allein genügt
  für keine der obigen Erfolgsbedingungen.

| Ort | Takte | Alle Gewinner /240 | Vorzeichen /240 | Rang /240 | Punkt /2.880 | Getrennt /120 | Umgekehrt /120 | Median G |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Ohne Pause | 0 | 224 | 224 | 230 | 15 | 114 | 0 | 2,755 |
| Vor dem ersten Namen | 1 | 1 | 3 | 228 | 1.034 | 112 | 0 | 0,664 |
| Vor `?` | 1 | 9 | 13 | 176 | 461 | 79 | 11 | 0,496 |
| Nach `?` | 1 | 0 | 0 | 4 | 2.865 | 0 | 104 | −0,570 |
| Nach der Frage | 1 | 0 | 95 | 229 | 2.880 | 114 | 2 | 1,903 |
| Vor dem ersten Namen | 2 | 0 | 1 | 222 | 1.612 | 99 | 1 | 0,305 |
| Vor `?` | 2 | 0 | 0 | 3 | 2.182 | 0 | 112 | −1,515 |
| Nach `?` | 2 | 0 | 0 | 1 | 2.880 | 0 | 114 | −1,113 |
| Nach der Frage | 2 | 0 | 21 | 213 | 2.880 | 103 | 8 | 0,624 |

## Was die Umkehr ausschließt

Von 114 ursprünglich richtig getrennten Paaren kehren 110 bei zwei
Takten vor `?` die Rangfolge vollständig um. Verschieben wir dieselben
zwei Takte vom Anfang vor `?`, kehren 98 von 99 zuvor getrennten Paaren
die Rangfolge um. Diese zweite Kontrolle hält die Gesamtdauer konstant.

Für diese 98 Fälle beträgt der Median des kleinsten maximalen Fehlers
einer rein additiven Erklärung 1,835 Logitdifferenzen. Selbst wenn man
in jedem Paar vorab einen gemeinsamen nichtnegativen Verstärkungsfaktor
frei wählen darf, bleiben im Median 1,501. Nach dem
[Lean-Beweis](https://github.com/SirGator/NERVA_Math/blob/8b5c9ce/docs/context-binding.md)
ist der minimale Fehler bei festem Faktor $k$ gleich
$|G_\mathrm{neu}-k G_\mathrm{alt}|$. Bei der Vorzeichenumkehr minimiert
$k=0$ diesen Ausdruck. Diese Rechnung prüft die vier Differenzen
zwischen den beiden Zahlneuronen. Sie erklärt die Konkurrenz mit dem
Punkt nicht. Der [Zelltausch](dialog-words-delay-cells.md) prüft
als Nächstes den Ort der Wechselwirkung.

## Reproduktion

161.280 vollständige Vektoren aus elf Logits. Die 40.320 Gewinner bei
Pause vor `?` stimmen mit der unabhängigen freien Generierung überein.
Bei null Takten stimmen die vier Platzierungen für alle Logits exakt
überein. 30,89 CPU-s, höchster RSS 42.040 KiB je Prozess.

~~~sh
cd docs/benchmarks
python3 -B tools/dialog_word_delay_scores.py dialog-words/delay-scores.json.gz
python3 -B -m unittest discover -s tools -p 'test_dialog_word_delay_scores.py'
~~~

[Auswertung](tools/dialog_word_delay_scores.py) · [Rohdaten](dialog-words/delay-scores.json.gz)
