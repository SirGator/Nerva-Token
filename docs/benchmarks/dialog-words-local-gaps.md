# Welche Pausen darf ein unbekannter Name enthalten?

In diesem Entwicklungsversuch gelingen bei `g012-late` **44 von 288**
Namenspaaren durchgängig über sechs Zeitlagen der Definition. Davon
stammen 6, 38 und 0 aus den drei Starts. Werden auch die drei
Verschiebungen in der anschließenden Frage verlangt, schafft keines
der 60 Netze ein Paar. Die Zeit der Frage begrenzt also die gemessene
Robustheit zusätzlich zur Zeit der Definition.

## Derselbe Fall unter mehreren Zeitbedingungen

Wie im [Rhythmustest](dialog-words-rhythm.md) erhält jedes Netz eine
gleichbleibende Frage zu einem von 48 unbekannten Namen. In einer
Definition stimmt der Name, in der anderen sind seine zwei Endsilben
vertauscht. Für ein Paar müssen die ersten Ausgabezeichen in beiden
Fällen stimmen, also die passende Zahl und das Fragezeichen für die
fehlende Information. Eine Vierergruppe verlangt das für beide
Fragerichtungen. Alle Vergleiche verwenden den eingefrorenen Graphen.

Im Training ist die Eingabefolge bei einer Definition `Ein`, Leerzeichen,
erste, zweite, dritte Silbe und weiterer Text. Jede Ziffer im Namen
eines Versuchs steht für einen Platz hinter der entsprechenden Anzahl
von Tokenereignissen. 0 bedeutet keine Pause. Pro Update wird genau
eine Ziffer aus einem ausgeglichenen Block gezogen. `g345` enthält
daher **eine** Pause, die vor, zwischen oder nach den Endsilben liegt.
Die gleichen Positionen gelten bei den eingestreuten Fragen ohne
Definition. `late` beginnt damit ab Update 1.909, `all` schon ab 1.

Die ersten vier Messspalten zeigen Einzelbedingungen. »Geübt« ist
die Schnittmenge der Paare über alle im Pausenplan benannten Zeiten.
»Mit 0« verlangt zusätzlich den normalen Takt. »Alle 6« umfasst
den normalen Takt und alle fünf Pausenpositionen 1 bis 5.
Die letzte Spalte zählt vollständige Vierergruppen unter denselben
sechs Bedingungen. Alle anderen Spalten zählen Paare von 288.

| Plan | Normal | Nach 5 | Nach 3 | Nach 4 | Geübt | Mit 0 | Alle 6 | Vierer /144 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| g3-late | 0 | 0 | 178 | 21 | 178 | 0 | 0 | 0 |
| g4-late | 116 | 72 | 41 | 176 | 176 | 116 | 1 | 0 |
| g5-late | 98 | 122 | 17 | 146 | 122 | 96 | 0 | 0 |
| g35-late | 10 | 7 | 5 | 11 | 2 | 1 | 0 | 0 |
| g345-late | 32 | 128 | 132 | 173 | 93 | 20 | 17 | 5 |
| g135-late | 21 | 106 | 161 | 172 | 87 | 17 | 17 | 3 |
| g12-late | 0 | 0 | 173 | 12 | 174 | 0 | 0 | 0 |
| g012-late | 60 | 102 | 129 | 142 | 50 | 50 | 44 | 13 |
| g035-late | 1 | 0 | 3 | 1 | 0 | 0 | 0 | 0 |
| g0345-late | 11 | 6 | 3 | 10 | 0 | 0 | 0 | 0 |
| g3-all | 1 | 0 | 128 | 31 | 128 | 0 | 0 | 0 |
| g4-all | 109 | 94 | 45 | 159 | 159 | 109 | 0 | 0 |
| g5-all | 110 | 103 | 0 | 55 | 103 | 97 | 0 | 0 |
| g35-all | 43 | 73 | 65 | 101 | 50 | 32 | 22 | 8 |
| g345-all | 2 | 73 | 90 | 96 | 68 | 1 | 1 | 0 |
| g135-all | 10 | 2 | 2 | 8 | 0 | 0 | 0 | 0 |
| g12-all | 1 | 0 | 154 | 46 | 156 | 0 | 0 | 0 |
| g012-all | 5 | 5 | 13 | 15 | 0 | 0 | 0 | 0 |
| g035-all | 0 | 1 | 0 | 1 | 0 | 0 | 0 | 0 |
| g0345-all | 25 | 15 | 15 | 28 | 6 | 6 | 0 | 0 |

`g3-late` trennt 178 Paare bei der geübten Pause und keines ohne
sie. `g345-late` trifft 93 Paare in allen drei geübten Zeitlagen,
davon 20 zusätzlich ohne Pause. Bei `g012-late` führen bereits
die beiden unterschiedlichen Plätze vor dem Namen und der Wechsel
mit dem normalen Takt zu 50 gemeinsam gelösten Paaren. Davon bestehen
44 auch die drei weiteren Verschiebungen in der Definition. Beim
Wechsel zwischen einer Pause vor und nach den Endsilben der *Frage*
ändern sich in dieser Variante 324 von 576 Entscheidungen. Das
Vertauschen der Endsilben der Frage bei konstanter Pause danach
ändert nur acht. Die Frage ist in diesem Vergleich stark von ihrem
zeitlichen Verlauf abhängig.

Allein bei normalem Takt schafft das ursprüngliche
[Training ohne Pausen](dialog-words-suffix.md) 145 Paare.
Der Vorteil für eine einzelne Zeitlage erlaubt keine Aussage über
eine allgemeine Verbesserung. 20 Pläne auf drei Entwicklungsstarts
sind eine Suche nach überprüfbaren Ansätzen. Die Positionen stammen
aus dem kontrollierten Versuchsaufbau. Es gibt keine Änderung der
Portbelegung, kein Signal für Wortgrenzen und keine neue Lernregel.

## Abgleich und Aufwand

Starts 16530–16532, je 3.816 Batches zu 24 Beispielen, gleiche Texte,
Reihenfolge, Vokabular und reguläre Ausgabe. Bei spätem Beginn sind
die eingefrorenen Modelle und Antworten nach Epoche 1 und 2 identisch
zur Referenz. 2.514.744 Übergänge und 183.168 freie Takte vor
Antworten je Netz. Zusätzlich 45.792 Takte bei spätem und 91.584 bei
frühem Beginn, jeweils multipliziert mit dem Anteil von Ziffern ungleich
null. Zwei getrennte Messungen reproduzieren die vier gemeinsamen
Bedingungen mitsamt der Differenz der Ausgabelogits.

Die Trainingseinheiten verbrauchten zusammen 13.189,17 CPU-s, das
Einfrieren und Auslesen 1.248,92 CPU-s, die Portkontrolle 1,64 CPU-s.
Die zusätzlichen Messungen kosteten 88,77 und 202,01 CPU-s.
Höchster erfasster RSS eines Einzelprozesses 399.680 KiB.

~~~sh
cd docs/benchmarks
t=tools/dialog_word
d=dialog-words
python3 -B "${t}_local_gaps.py" "$d/local-gaps.json.gz" --prior "$d/suffix.json.gz" --onset "$d/local-gaps-onset.json.gz" --rhythm "$d/local-gaps-rhythm.json.gz"
python3 -B tools/dialog_word_acquisition.py "$d/local-gaps.json.gz" --details
python3 -B tools/dialog_word_rhythm.py "$d/local-gaps.json.gz" "$d/local-gaps-rhythm.json.gz"
python3 -B tools/dialog_word_onset.py "$d/local-gaps.json.gz" "$d/local-gaps-onset.json.gz" --rhythm "$d/local-gaps-rhythm.json.gz"
~~~

Frisches Training mit `dialog_word_local_gaps.py`, leerem Ziel für das
Archiv und `--train FREIER_ORDNER --binary NEURAL_DIALOG --jobs 7`
ohne die Messarchive als Eingabe. Die beiden Folgearchive entstehen
mit `--root FREIER_ORDNER --binary NEURAL_DIALOG --jobs 2` und
jeweils frischem Zielpfad.
