# H70-M · Wann bedeutet ein anderes Aktivitätsmuster eine Korrektur?

**Die lokale Aktivitätsrichtung enthält Information über die frühere
Zuordnung. Ihre Wirkung hängt aber so stark von der Reihenfolge ab,
dass die Schreibregel das Ziel verfehlt.** Nach 64 gemischten Fülltokens
bewertet sie eine Korrektur in 83,73 % der Paare höher als eine Bestätigung,
wenn der betroffene Schlüssel zuerst gelernt wurde. Stand er an zweiter
Stelle, sinkt diese Quote auf 42,80 %. Im Verhaltenstest bestehen fünf
von zehn Graphen bei gemischten und einer von zehn bei periodischen
Folgen. Gefordert waren jeweils acht. Die Standardregel bleibt unverändert.

[Vorab festgelegter Versuch](h70-novelty-protocol.md) ·
[Zusätzliche Positionskontrolle](h70-position-protocol.md) ·
[Lokale Dynamik](../../examples/key_value_recall/edge_pattern.rs) ·
[Lean-Modell](https://github.com/SirGator/NERVA_Math/blob/4087a9a/Token/Memory/SynapticTrace.lean#L429)

![Links ändern sich die Rangquoten der Korrektur mit der ursprünglichen Position des Schlüssels. Rechts zeigt jede Zelle den Anteil vollständig gelöster Fälle für eine Schreibvariante und Füllbedingung.](h70-novelty.png)

## Was das Netz unterscheiden muss

Bei der Bestätigung hat das Netz zuvor etwa `3→0, 4→1, 5→2` gesehen,
bei der Korrektur `3→1, 4→0, 5→2`. Beide Folgen enden nach derselben
Ablenkung mit `3→0`. Alle Token sind gleich häufig. Bei der neuen
Bindung fehlte anfangs der Schlüssel 3 als Partner eines Werts.
Die Ablenkung am Ende besteht aus zwei Schlüsseln ohne Wert.

Die [passive Messung](../../examples/key_value_recall/edge_novelty.rs)
verändert den bisherigen Schreibpfad mit synaptischer Depression aus
[H70-L](h70-repetition.md) nicht. Pro Graph und Füllfolge vergleichen wir
144 gepaarte Fälle. Ein höheres Signal auf der linken Seite zählt einen
Punkt, Gleichstand einen halben. Die Rangquote misst, wie gut sich zwei
Vorgeschichten im direkten Vergleich ordnen lassen. Das Netz hat im
Betrieb nur eine Vorgeschichte.

| Vergleich | Sofort | 64 gemischt | 64 periodisch |
|---|---:|---:|---:|
| Korrektur gegen Bestätigung | 1,94 / 55,76 | 83,73 / 47,80 | 79,36 / 48,42 |
| Neue Bindung gegen Bestätigung | 100,00 / 99,17 | 80,33 / 58,28 | 79,70 / 57,62 |
| Korrektur gegen Ablenkung | 38,96 / 39,44 | 92,83 / 95,71 | 93,09 / 93,75 |

Jede Zelle zeigt **Muster / Menge** in Prozent. Die Menge vergleicht die
aktuelle Schreibstärke mit ihrer adaptierten Referenz. Für jeden Vergleich
muss das Muster mindestens 60 % erreichen und die Menge um mindestens
fünf Prozentpunkte übertreffen. Bei 64 bestehen Korrektur und neue Bindung
in beiden Umgebungen auf allen zehn Graphen. Beim Vergleich mit Ablenkung
bestehen nur einer bzw. drei. Sofort besteht keiner der drei Vergleiche
auf acht Graphen. Vor dem Werttoken liegt die symmetrische
Schlüsselkontrolle durchgehend bei 50 %.

## Was die Reihenfolge erklärt

Beim ersten Vergleich erscheint der spätere Zielwert in der Bestätigung
früher als in der Korrektur. Daher haben wir **nach** der ersten Auswertung
die Reihenfolge der beiden Anfangspaare vertauscht. Die übrigen Tokens
blieben gleich. $S_{ij}$ bezeichnet den Score beim letzten Wert, wenn
der abgefragte Schlüssel an Position $i$ und der Zielwert an Position $j$
standen. Der paarweise Kontrast lautet

$$C=\tfrac12[(S_{12}-S_{11})+(S_{21}-S_{22})].$$

| Füllfolge | Schlüssel zuerst | Schlüssel an zweiter Stelle | Rangquote des Kontrasts |
|---|---:|---:|---:|
| Keine | 1,94 % | 100,00 % | 96,74 % |
| 16 gemischt | 55,90 % | 99,08 % | 94,38 % |
| 64 gemischt | 83,73 % | 42,80 % | 71,41 % |
| 16 periodisch | 55,09 % | 98,89 % | 93,89 % |
| 64 periodisch | 79,36 % | 48,28 % | 70,78 % |

Der Kontrast verbindet die vier Scores **vor** der Rangbildung. Additive
Einflüsse der beiden Positionen heben sich mathematisch auf. Ein positiver
Rest ist auch durch eine Wechselwirkung der Positionen erklärbar. Die
hohe Quote zeigt daher noch keine zuverlässige Erkennung von Bindungen.
Der Kontrast steht dem Netz als Eingabe zu keinem Zeitpunkt zur Verfügung.

## Wie Adaption, Refraktärzustand und Plastizität zusammenwirken

Die Kante vergleicht ihre normierte Richtung $x$ aus vorheriger Quell-
und aktueller Zielaktivität mit der bisherigen Referenz $a$. Es gelten
$n=\|x-a\|^2/4$, $g=(1-r)n$ und $v=(1-d+dg)u$. Dabei ist $r$ die
relative Refraktärität, $d$ die Depression und $u$ der ursprüngliche
lokale Schreibbeitrag. Das Netz verwendet $v$ direkt an der jeweiligen
Kante. Der Summenscore dient der Messung.

Das [gemeinsame Modell in Lean](https://github.com/SirGator/NERVA_Math/blob/4087a9a/Token/Memory/SynapticTrace.lean#L429)
zeigt unter anderem, dass $0\le r\le 1/2$, $0\le d\le 15/16$ und
$|(1-d)u|\le |v|\le |u|$ gelten. Für eine unveränderte lokale Richtung
und $q_i=|u_i|/(0.01+|u_i|)$ sinkt die Neuheit gemäß

$$n_k=n_0\prod_{i=1}^{k}(1-q_i/4)^2.$$

Wenn die Schreibstärke null ist, findet keine weitere Adaption statt.
Die Neuheit kann bei gleicher Eingabe im Netz trotzdem variieren, weil
sich die Aktivitätsrichtung ändern kann. Identische Folgen von Richtung
und Schreibbetrag ergeben aus demselben Start denselben Zustand
$(a,r,d)$. Die vorzeichenbehaftete Synapsenspur kann abweichen.

### Woher der Unterschied im Signal kommt

Für die nachträgliche Zerlegung sind $p$ und $h$ die jeweils über alle
Kanten normierten Beträge von $u$ und $du$. Die Normierung ergibt bei
fehlender Gesamtaktivität null. Für jede Kante gilt

$$
hg = \frac{p\|x\|^2}{4} + \frac{p\|a\|^2}{4}
- \frac{p\langle x,a\rangle}{2}
+ (h-p)n - hrn .
$$

Die Tabelle zeigt die mittlere Differenz **Korrektur minus Bestätigung**
in Millionsteln des Scores bei gemischten Folgen. Der erste Term fällt
hier bis auf Rundung weg. Jede Zeile wurde gegen die unabhängig
aufgezeichneten Scores für Richtung, Neuheit ohne Refraktärfaktor und
Gesamtsignal geprüft.

| Fülltokens und Position | Stärke der Referenz | Ausrichtung zu $a$ | Umgewichtung durch $d$ | Anteil von $r$ | Gesamtdifferenz |
|---|---:|---:|---:|---:|---:|
| 0, erste | +20,05 | −6.828,25 | −663,66 | +3.121,71 | −4.350,15 |
| 0, zweite | +8,97 | +12.169,67 | −13,60 | −4.742,18 | +7.422,85 |
| 64, erste | −0,22 | +410,43 | −1,17 | −155,00 | +254,04 |
| 64, zweite | −8,26 | −61,07 | −53,24 | +88,61 | −33,95 |

Die Ausrichtung zur Referenz wechselt das Vorzeichen bereits vor der
Refraktärkorrektur. Bei 64 und erster Position beträgt der mittlere Score
0,150473 für Korrekturen und 0,150219 für Bestätigungen. Hinter einer
Rangquote von 83,73 % steht also eine Differenz von nur 0,000254.
Die Zerlegung beschreibt denselben beobachteten Verlauf. Sie schätzt
keinen kausalen Effekt des Abschaltens ganzer Mechanismen.

## Was bei tatsächlichen Schreibvorgängen erhalten bleibt

Der [Verhaltenstest](../../examples/key_value_recall/edge_correction.rs)
nutzt vier belegte Schlüssel und drei Werte. Pro Graph und Variante
trainieren wir den linearen Lesekopf mit dem gleichen D216-Plan.
Die Schreibregel gilt durchgehend ab der ersten Eingabe, auch beim
Kopftraining. Es gibt keinen externen Freigabezeitpunkt. Für die
unabhängigen Testzweige werden Netz, Adaption und Refraktärzustand
gemeinsam wiederhergestellt.

- **Off** verwendet die gelernte Schreibregel ohne zusätzliche Dämpfung.
- **Shadow** verwendet ausschließlich die Depression aus H70-L.
- **Pattern** gibt pro Kante abhängig von $g$ einen Teil der Dämpfung frei.
- **Matched** verteilt die Freigabe mit einem einheitlichen Faktor. Bei
  identischem Start ist die zusätzliche Schreibmenge vor Rundung und
  Begrenzung gleich. Die weiteren Verläufe können auseinanderlaufen.

| Nach 64 Fülltokens | Beide Korrekturen | Übrige sechs Antworten | Bestätigung | Ablenkung | Neue Bindung | Alle 20 |
|---|---:|---:|---:|---:|---:|---:|
| Gemischt · Off | 82,14 | 71,32 | 70,52 | 80,24 | 79,27 | **41,41** |
| Gemischt · Shadow | 31,27 | 61,10 | 65,19 | 79,81 | 77,62 | 11,59 |
| Gemischt · Pattern | 40,26 | 75,92 | 76,22 | 86,71 | 87,11 | 22,51 |
| Gemischt · Matched | 37,52 | 73,90 | 73,08 | 87,64 | 85,38 | 19,78 |
| Periodisch · Off | 43,53 | 12,16 | 15,76 | 9,38 | 13,65 | 1,20 |
| Periodisch · Shadow | 25,60 | 27,94 | 35,98 | 34,79 | 33,92 | 2,60 |
| Periodisch · Pattern | 31,61 | 34,26 | 41,52 | 38,90 | 38,89 | **4,76** |
| Periodisch · Matched | 30,33 | 32,06 | 40,19 | 39,18 | 37,62 | 4,68 |

Angaben in Prozent. Für alle 20 Antworten müssen die vier ursprünglichen
Werte, jeweils vier Antworten nach beiden alternativen Korrekturen sowie
je vier nach Bestätigung und Ablenkung stimmen. Jede Zeile umfasst
38.400 Fälle mit gemeinsamen Präfixen. Die neue Bindung ist ein separater
Test mit 9.600 Präsentationen. Das erste Paar kommt erst nach der
Ablenkung und alle vier Werte müssen stimmen. Die Quoten messen den
Abruf. Sie garantieren keine unveränderten einzelnen Synapsenzustände.

Bei gemischten Folgen schaffen alle zehn Graphen die geforderten fünf
Prozentpunkte mehr Gesamttreffer als Shadow und halten die Schutzgrenzen
ein. Nur fünf schaffen auch zwei Punkte mehr als Matched. Bei periodischen
Folgen liegen Pattern und Matched nur 31 Gesamttreffer auseinander
(1.828 gegenüber 1.797). Ein Graph erfüllt alle Kriterien.

## Konsequenz

[H70-N](h70-prediction.md) prüft den Vorhersagefehler bei beiden
ursprünglichen Positionen und isoliert den Einfluss der Erwartung.

Wir behalten die Regel als Versuch im Benchmark. Ein sinnvoller nächster
Test ist ein Vergleich der **lokalen Spur vor der Eingabe mit dem
erwarteten Schreibbeitrag bei Bestätigung**. Dafür sollte bei festem
Schlüssel, Wert, Abstand und ausgeglichener Reihenfolge gemessen werden,
ob ein Vorhersagefehler die Richtung der Korrektur positionsübergreifend
anzeigt. Zuerst muss dieser Vergleich ohne Eingriff gelingen. Eine
stärkere Freigabe allein würde auch die Fälle mit falschem Vorzeichen
verstärken.

Der Versuch betrifft eine synthetische Zuordnungsaufgabe mit zehn
Graphen. Einige korrigierte Endbelegungen können im Training vorkommen.
Die Messung erlaubt keine Aussage zur Qualität frei erzeugter Sprache.

## Daten und Reproduktion

[4.760 Zeilen zur Neuheit](h70-novelty.tsv) ·
[3.570 Zeilen zur Position](h70-position.tsv) ·
[340 Zeilen zur Zerlegung](h70-components.tsv) ·
[680 Zeilen zum Verhalten](h70-correction.tsv) ·
[Grafikskript](tools/h70_novelty_plot.py)

Token `799e503`, NERVA `af5616a`, NERVA_Math `4087a9a`, CPU,
Rust 1.101.0 und Python 3.14.10. Alle vier Tabellen wurden bytegleich
reproduziert. Die wiederholten Läufe prüfen die Deterministik derselben
Stichprobe. Bash im Token-Repository mit NERVA als Nachbarverzeichnis.

```bash
set -eo pipefail
out=$(mktemp -d)
mkdir -p "$out"/{novelty,position,components,correction}
export out
tools=docs/benchmarks/tools
cargo build --locked --release --example key_value_recall
for study in novelty position components
do
  export study
  printf '%s\n' {7101..7110} | xargs -P 8 -n 1 sh -ec '
    target/release/examples/key_value_recall "--h70-$study" "$1" > "$out/$study/$1.tsv"' _
done
printf '%s\n' {7101..7110}-{Off,Shadow,Pattern,Matched} | xargs -P 8 -n 1 sh -ec '
  target/release/examples/key_value_recall --h70-correction \
    "${1%-*}" "${1#*-}" > "$out/correction/$1.tsv"' _
for study in novelty position components correction
do
  runner=(python3 -B "$tools/h70_${study}_report.py")
  case "$study" in
    position) runner=(python3 -B "$tools/h70_novelty_report.py" --positions "$out/novelty.tsv") ;;
    components) runner+=(--original "$out/novelty.tsv" --positions "$out/position.tsv") ;;
  esac
  "${runner[@]}" --combine "$out/$study/"*.tsv > "$out/$study.tsv"
  cmp "$out/$study.tsv" "docs/benchmarks/h70-$study.tsv"
  "${runner[@]}" "$out/$study.tsv"
done
cargo test --locked --release --features checkpoint --all-targets
python3 -B -m unittest discover -s "$tools" -p 'test_h70*.py'
```

Die Grafik lässt sich mit Matplotlib 3.11.2 über
`python3 -B docs/benchmarks/tools/h70_novelty_plot.py` erzeugen.
Im Math-Repository prüft `lake env lean -DwarningAsError=true Token/Memory/SynapticTrace.lean`
die Aussagen im Namensraum `PatternNovelty`.
