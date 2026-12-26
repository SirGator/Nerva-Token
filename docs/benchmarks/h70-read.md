# H70-G · Wann hilft selektives Lesen?

**Das gelernte Lesegatter verschlechtert den Abruf auf 28 von 30
Testgraphen nach 64 Fülltokens.** Im Mittel sinkt der Anteil vollständig
richtiger Änderungen von 21,91 % auf 8,44 %. Wir können den größten
Teil des Verlusts beim Lesen einer bereits vorhandenen Spur reproduzieren.
Offenes Lesen bleibt der Standard.

[Vorabplan](h70-read-protocol.md) · [1.440 Messzeilen](h70-read.tsv) ·
[Versuch](../../examples/key_value_recall/edge_read.rs) ·
[Auswertung](tools/h70_read_report.py)

## Wo entsteht der Verlust?

Vier Zuordnungen werden gespeichert. Nach der Ablenkung prüfen wir alle
vier Antworten und ersetzen einen Wert auf zwei alternative Arten.
Ein vollständiger Treffer verlangt alle zwölf Antworten richtig.
Die Abfragen beginnen jeweils aus neuronaler Ruhe. Alle Arme verwenden
die Schreibregel aus [H70-F](h70-joint.md) und dieselbe Trainingsvorschrift
für den linearen Lesekopf bei 0, 16 und 64 Fülltokens. Jeder Arm erhält
einen eigenen Kopf. Die Löschkontrolle verwendet den Kopf von Adaptive.

Vollständige Treffer nach **64 Fülltokens** in Prozent. Jede Kohorte
umfasst zehn Graphen und zwei Füllfolgen mit je 960 Fällen pro Graph.
Die ersten beiden Kohorten stammen aus F. Die letzte verwendet zehn
weitere Graphen und neue Füllfolgen. Die Grammatik bleibt gleich.
Die 15 Ausgangsbelegungen und 16 Reihenfolgen sind vom Training
getrennt. Geänderte Endbelegungen
können bereits im Training vorgekommen sein.

| Eingriff | original | new | fresh | Alle 30 |
|---|---:|---:|---:|---:|
| OpenRead · volle Spur | 24,72 | 23,48 | 17,54 | 21,91 |
| Scalar · konstant | 24,70 | 23,50 | 17,56 | 21,92 |
| TraceOnly · nur Spurbetrag | 24,70 | 23,50 | 17,56 | 21,92 |
| Adaptive · durchgehend aktiv | 10,35 | 8,68 | 6,29 | 8,44 |
| QueryOnly · nur beim Abruf | 10,18 | 8,80 | 6,33 | 8,44 |
| StaticQuery · nur Spurbetrag beim Abruf | 24,73 | 23,48 | 17,54 | 21,92 |
| PrefixOnly · nur bis zum Schlussmarker | 25,12 | 23,29 | 18,36 | 22,26 |
| Erased · Spur beim Abruf gelöscht | 0,00 | 0,00 | 0,00 | 0,00 |

* **Gleiche gespeicherte Spur.** QueryOnly und OpenRead verarbeiten
  alle Eingaben einschließlich Schlussmarker identisch. Bei adaptivem
  Abruf gelingen 4.860 von 57.600 Fällen, bei offenem Abruf 12.621.
  Auch der jeweilige Lesekopf wurde für seine Abrufregel neu trainiert.
* **Gleiche adaptive Verarbeitung bis zur Abfrage.** Mit offenem Abruf
  gelingen 12.820 Fälle, mit adaptivem Abruf 4.863. Der kleine Unterschied
  zwischen PrefixOnly und OpenRead wechselt je nach Graph das Vorzeichen.
* **Vor der Änderung.** Bei den zehn weiteren Graphen sind unter
  OpenRead 45,52 % der Vierergruppen vollständig richtig, unter
  QueryOnly 22,79 %. Ein Teil des Problems besteht schon vor dem
  Überschreiben.

Auch bei kürzeren Ablenkungen sinkt die Quote. Ohne Fülltokens erreicht
Adaptive 47,43 % gegenüber 58,56 % für OpenRead, nach 16 Tokens 28,63 %
gegenüber 43,91 %. Die Wiederholung derselben Folge bei Länge null dient
der Kontrolle. Fälle teilen sich Präfixe und sind voneinander abhängig.

**Jedes der drei vorab festgelegten Kriterien erreicht in jeder Kohorte
0 von 10 Graphen.** Gefordert waren jeweils mindestens acht. Das gilt
für die Gesamtregel, den isolierten Abruf und den zusätzlichen Nutzen
nach adaptiver Eingabe. Alle 120 OpenRead-Zeilen der ersten beiden
Kohorten stimmen in sämtlichen Zählern mit JointLong aus F überein.

## Warum hat die Suche diese Regel gewählt?

Die [31 Bewertungen](h70-read-fit.tsv) der [Parametersuche](tools/h70_fit_read.py)
ergaben (6, −12, 16, 0, 0). Ein Spurbetragsterm verbesserte die gewählte
Konstante in der zweiten Suchstufe nicht. Scalar und TraceOnly sind
deshalb exakt dieselbe Kontrolle. Auch der letzte Term für das
Zusammenspiel von Polarität, Aktivität und Spur erhielt Gewicht null.

In einer **nachträglichen Diagnose** haben wir die
[Validierungsaufgabe](h70-read-validation.tsv) mit eingefrorenen
Gatterparametern wiederholt. Eingaben, Füllfolgen, Verlustfunktion und
Anpassung des Lesekopfs bleiben gleich. Wir variieren allein die
Graphinitialisierung. Kleinere mittlere negative Log-Likelihood (NLL)
ist besser.

| Graphen | OpenRead | Scalar | Adaptive | Adaptive besser als OpenRead |
|---|---:|---:|---:|---:|
| Suche, Seed 881 | 0,430814 | 0,430526 | 0,409755 | 1/1 |
| Suche, Seed 883 | 0,330706 | 0,330777 | 0,338374 | 0/1 |
| Suche, Mittel | 0,380760 | 0,380651 | 0,374065 | 1/2 |
| original | 0,375527 | 0,375456 | 0,447584 | 1/10 |
| new | 0,359844 | 0,359887 | 0,470497 | 0/10 |
| fresh | 0,364785 | 0,364834 | 0,471495 | 0/10 |

Der Gewinn auf Seed 881 überwiegt im Suchmittel den Verlust auf 883.
Auf den 30 anderen Graphen steigt die NLL im Mittel von 0,366718 auf
0,463192. Schon die ursprüngliche Zielgröße überträgt sich schlecht.
Der Wechsel von der NLL zur strengen Trefferquote kann den Befund
somit allein nicht erklären.

## Wie selektiv war das Gatter?

Für die gewählte Regel mit begrenzten Quell- und Zielaktivitäten x und y
gilt im [reellen Modell](https://github.com/SirGator/NERVA_Math/blob/a29a6e2/Token/Memory/SynapticTrace.lean)

    r = sigmoid(6 − 12 |x| + 16 |y|)
    r < 1/2  genau dann, wenn  |x| > 1/2 + 4/3 |y|

Weil |x| höchstens eins ist, kann nur eine Kante mit |y| unter 3/8
weniger als die Hälfte ihrer Spur beitragen. Bei |s| bis 0,9 bleibt
der Übertragungsfaktor 1 + r s in reeller Arithmetik strikt zwischen
0,1 und 1,9. Diese Schranken beschreiben die lokalen Faktoren.
Sie garantieren weder die Abrufgüte noch identische FP32-Rundung.

Die [zusätzliche Aktivitätsmessung](h70-read-activity.tsv) verwendet
QueryOnly in der Kohorte fresh nach 64 Fülltokens vor der Änderung.
Wir prüfen die Schwelle anhand der gemessenen Aktivitäten. Gezählt
werden Übertragungen mit Spur und Amplitude jeweils ungleich null.
Im ersten Schritt aus Ruhe gibt es keine solche Übertragung.

| Schritt | Anteil unter der Schwelle | Anteil der vergleichbaren Kanten mit Schwellenwechsel |
|---|---:|---:|
| 2 | 29,58 % | 64,89 % |
| 3 | 9,79 % | 17,74 % |
| 4 | 10,09 % | 17,81 % |

Vergleichbar ist eine Kante pro Präfix und Schritt, wenn sie bei
mindestens zwei der vier Anfragen beiträgt. Ein Wechsel verlangt
mindestens eine Anfrage auf jeder Seite der Schwelle. Die Regel
reagiert auf die Anfrage. Der Versuch liefert keinen Hinweis, dass
die Auswahl für die richtige Antwort nützlich ist.

## Übertragung auf Buchtext

Für diesen explorativen Vergleich behalten wir die Schreibregel
(−5, 8, −12, 0) aus dem [Textversuch H70-D](h70-local.md) bei.
Nur die Leseparameter stammen aus G. Wir verwenden zwei eingefrorene
Modelle, PG55 und PG16 mit je vier Passagen pro Modell und Buch.
Die [16 Messzeilen](h70-read-books.tsv) umfassen je Variante insgesamt
2.048 vorgegebene Folgeziele nach jeweils 256 Eingabetokens.

| Variante | Mittlere NLL in Nats pro Ziel |
|---|---:|
| Grundmodell | 5,598506854 |
| Volle Spur | 5,598554121 |
| Konstante Lesestärke | 5,598553727 |
| Adaptives Lesen | 5,598525277 |
| Adaptives Lesen mit einmaliger Löschung nach 256 Tokens | 5,598506062 |
| Spurbeitrag durch FP32-Rundung unwirksam | 5,598506854 |

Die adaptive Regel verringert den Abstand zum Grundmodell. In allen
vier Modell-Buch-Kombinationen bleibt die NLL bei durchgehendem Lesen
höher als beim Grundmodell. Die einmalige Löschung liegt im Mittel
weniger als ein Millionstel Nat darunter. Danach wird erneut geschrieben.
Das ist kein belastbarer Vorteil für Sprache. Der
[Generationstest](../../tests/synaptic_trace.rs) prüft 16 frei erzeugte
Schritte auf reproduzierbare Logits. Die Qualität frei generierter Texte
bleibt offen.

## Konsequenz für die nächste Suche

Offenes Lesen bleibt die Referenz. Vor der nächsten Auswahl sollten
mehrere getrennte Graphgruppen zur Anpassung und Validierung dienen.
Ein Kandidat sollte einen Gewinn auf mehreren Initialisierungen zeigen
und zusätzlich die vollständige Trefferquote erhalten. Dafür sind
frische Prüfgraphen nötig, da die hier untersuchten Graphen bereits
zur Diagnose beigetragen haben.

[H70-H](h70-multigraph.md) prüft diese Auswahl auf zehn
Initialisierungen und trennt im Abschlusstest den Einfluss
der Initialisierung und der Füllfolgen.

## Reproduktion

Token `3787ea6`, [NERVA `25fee51`](https://github.com/SirGator/NERVA/commit/25fee51),
NERVA_Math `a29a6e2`, CPU, Rust 1.101.0, Python 3.14.10.
Die Parametersuche, die 1.440 Hauptmessungen, die Validierungs- und
Aktivitätsdiagnosen sowie die Textmessung wurden bytegleich reproduziert.
Die folgenden Bash-Befehle laufen im Token-Repository. Für den letzten
Block bezeichnen `MODEL37` und `MODEL91` die beiden
[Medium-Archive](h70-intrinsic.md) und `CORPUS` das Verzeichnis der
Textdateien aus D.

```bash
set -eo pipefail
out=$(mktemp -d)
mkdir -p "$out/cells"
tools=docs/benchmarks/tools
bin=target/release/examples/key_value_recall
cargo build --locked --release --example key_value_recall
python3 -B "$tools/h70_fit_read.py" > "$out/fit.tsv"
cmp "$out/fit.tsv" docs/benchmarks/h70-read-fit.tsv
original=(801 809 811 821 823 827 829 839 853 857)
new=(1009 1013 1019 1021 1031 1033 1039 1049 1051 1061)
fresh=(1103 1109 1117 1123 1129 1151 1153 1163 1171 1181)
seeds=("${original[@]}" "${new[@]}" "${fresh[@]}")
for seed in "${seeds[@]}"
do
  if [ "$seed" -lt 1000 ]; then
    fillers=(911 919)
  elif [ "$seed" -lt 1100 ]; then
    fillers=(929 937)
  else
    fillers=(941 947)
  fi
  "$bin" --h70-read "$seed" "${fillers[@]}" 6 -12 16 0 0 > "$out/cells/$seed.tsv"
done
python3 -B "$tools/h70_read_report.py" --combine "$out"/cells/*.tsv > "$out/read.tsv"
cmp "$out/read.tsv" docs/benchmarks/h70-read.tsv
python3 -B "$tools/h70_read_report.py" "$out/read.tsv"
"$bin" --h70-read-activity "${fresh[@]}" > "$out/activity.tsv"
cmp "$out/activity.tsv" docs/benchmarks/h70-read-activity.tsv
{
  printf 'seed\topen_read\tscalar\tadaptive\n'
  printf '%s\n' 881 883 "${seeds[@]}" | xargs -P 8 -n 1 "$bin" --h70-read-validation | sort -n
} > "$out/validation.tsv"
cmp "$out/validation.tsv" docs/benchmarks/h70-read-validation.tsv

cargo build --locked --release --features checkpoint --example train_text
python3 -B "$tools/h70_read_books.py" "$MODEL37" "$MODEL91" \
  "$CORPUS/pg55.txt" "$CORPUS/pg16.txt" 6 -12 16 0 0 > "$out/books.tsv"
cmp "$out/books.tsv" docs/benchmarks/h70-read-books.tsv
```
