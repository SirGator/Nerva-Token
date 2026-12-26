# H70-L · Wie Wiederholungen das synaptische Gedächtnis stören

**Bei Wiederholung bleibt die gesamte Schreibmenge fast gleich.
Die Beiträge heben sich auf derselben Synapse seltener auf.**
Nach 64 Fülltokens steigt der Anteil gesättigter Spuren von
1,15 % auf 2,90 %. Gleichzeitig sinkt der Anteil vollständig
gelöster Änderungsfälle von 60,11 % auf 2,60 %. Die beiden lokalen
Dämpfungsregeln vermeiden in der Messstichprobe die Sättigung,
verfehlen aber beide das vorab festgelegte Leistungsziel.

[Versuchsplan](h70-repetition-protocol.md) ·
[12.960 Verhaltensmessungen](h70-repetition.tsv) ·
[2.880 Spurendatensätze](h70-accumulation.tsv) ·
[750 zusätzliche Eingriffe](h70-release.tsv) ·
[Versuchscode](../../examples/key_value_recall/edge_repetition.rs)

![Nach 64 Tokens ist die gesamte Schreibmenge in drei Wiederholungsbedingungen fast gleich. Verschiedene lokale Eingriffe helfen beim Aktualisieren oder beim Bewahren jeweils unterschiedlich.](h70-repetition.png)

Links steht die gesamte Balkenhöhe für die Summe der Beträge aller
Schreibbeiträge pro Kante. Der dunkle Teil zeigt, wie viel sich nach
Verrechnung der Vorzeichen ergibt. Die Prozentzahl gibt das Verhältnis
beider Summen an. Rechts muss für die letzte Spalte jede der zwölf
Antworten stimmen.

## Wie wir Wiederholung und Schreiben trennen

Wie in [H70-K](h70-diversity.md) läuft der Graph bis in die Abfrage
durch. Jede Frage startet mit einer Kopie desselben Zustands. Nach vier
Schlüssel-Wert-Paaren sieht der Graph Blöcke von jeweils vier Schlüsseln.
Jeder Schlüssel erscheint gleich oft. Wir variieren die Zahl direkt
aufeinanderfolgender identischer Blöcke. R1 wechselt den Block jedes Mal,
R4 wiederholt ihn viermal und R16 sechzehnmal. Jede Bedingung umfasst
zwölf Listen, die alle sechs zyklisch verschiedenen Reihenfolgen im
ersten Block abdecken. Die ersten 16 Tokens von R4 und R16 sind
paarweise identisch. Dort stimmen sämtliche Zähler und Spurensummen
überein.

Die zehn Graphen und Testfolgen sind neu. Pro Graph und Regel trainieren
wir drei Leseköpfe mit den drei D216-Plänen aus K. Die neuronalen
Gewichte bleiben fest. Jede Schreibregel gilt vom ersten Token an,
auch beim Einlesen der Nutzdaten und bei beiden möglichen Änderungen.
Keine der vier Regeln kennt den Beginn oder das Ende der Ablenkung.
Der [Vorabplan](h70-repetition-protocol.md) enthält Formeln und
Entscheidungsschwellen.

## 1. Wird bei Wiederholung mehr geschrieben?

Wir messen an den 2.048 Kanten pro Graph die Änderungen vor der
Begrenzung der Spur. Die Stichprobe enthält pro Folge die 15
Testbelegungen in je vier Präsentationsreihenfolgen. Der Messpunkt
liegt vor dem Schlussmarker und vor der Ersetzung. Für die Regel
aus K ohne zusätzliche Dämpfung ergeben sich nach 64 Fülltokens
folgende Werte.

| Maß | R1 | R4 | R16 | Graphen über der Schwelle für R16 gegenüber R1 |
|---|---:|---:|---:|---:|
| Mittlere Summe der Schreibbeträge pro Kante | 0,28968 | 0,28899 | 0,28962 | 0/10 |
| Betrag der Summe im Verhältnis zur Schreibmenge | 28,18 % | 33,65 % | 50,36 % | 10/10 |
| Kanten bei ±0,9 am Ende | 1,15 % | 1,78 % | 2,90 % | 10/10 |
| Schreibschritte mit Grenzüberschreitung | 0,59 % | 0,87 % | 1,63 % | deskriptiv |
| RMS-Abweichung von der rein gealterten Spur | 0,17291 | 0,18483 | 0,21470 | 9/10 |

Bei keinem Graphen steigt die Schreibmenge um die geforderten 10 %.
Die Beiträge zeigen aber häufiger in dieselbe Richtung. Wenn sich
beispielsweise +0,1 und −0,1 abwechseln, ist die Summe ihrer Beträge
genauso groß wie bei zweimal +0,1. Nur im zweiten Fall verstärken
sie sich. Dieses Richtungsmaß berücksichtigt weder Zerfall noch
Begrenzung. Die tatsächliche Spurabweichung enthält beide Effekte.

Die Änderungen der Reihenfolge betreffen zugleich die Häufigkeit
einzelner Übergänge. Wir können aus diesen Messungen keinen bestimmten
Übergang oder eine einzelne gesättigte Kante als Ursache benennen.

## 2. Welche Regel bewahrt alte Werte und nimmt neue auf?

In jedem Änderungsfall muss der Kopf zuerst alle vier Werte richtig
lesen. Danach muss er für denselben Schlüssel beide möglichen
alternativen Werte in getrennten Fortsetzungen korrekt übernehmen.
Alle drei unveränderten Werte müssen in beiden Fortsetzungen stimmen.
Pro Zelle der folgenden Tabelle messen wir 345.600 Fälle aus zehn
Graphen, drei Köpfen, zwölf Füllfolgen, 15 Belegungen, 16 Reihenfolgen
und vier möglichen Ersetzungsschlüsseln. Bei Länge null sind die
Füllbedingungen identisch. Entscheidungen zählen die Graphen als
Wiederholungen.

| Regel | Sofort | R1 nach 16 | R16 nach 16 | R1 nach 64 | R4 nach 64 | R16 nach 64 |
|---|---:|---:|---:|---:|---:|---:|
| Off · unverändert | 66,47 % | 64,61 % | 57,55 % | 60,11 % | 31,23 % | 2,60 % |
| Half · pauschal halbiert | 68,15 % | 66,40 % | 59,29 % | 60,10 % | 38,32 % | 5,23 % |
| Agreement · gleichgerichtete Beiträge gedämpft | 43,85 % | 8,27 % | 6,90 % | 0,34 % | 0,68 % | 0,95 % |
| Depression · Erholung über die Zeit | 26,03 % | 19,42 % | 17,25 % | 17,15 % | 12,29 % | 3,29 % |

Bei Off verlieren alle zehn Graphen nach 64 Tokens mindestens
15 Prozentpunkte von R1 zu R16. **Keine der beiden lokalen Regeln
erfüllt auf einem der zehn Graphen das gemeinsame Erfolgskriterium.**
Die Halbierung erzielt bei R16 die höchste Quote mit 18.083 von
345.600 Fällen. Die unveränderte Regel löst 8.989 Fälle. Beide
Ergebnisse sind für verlässliche Aktualisierungen zu niedrig.

Die Einzelmessungen erklären, warum eine geringere Sättigung als
Erfolgsmaß allein ungeeignet ist.

- **Agreement** übernimmt bei R16 beide neuen Werte in 91,14 % der
  Fälle. Alle sechs Antworten zu den übrigen Werten stimmen jedoch
  nur in 2,88 %. Bereits vor der Ersetzung sind lediglich 2,86 %
  der Vierergruppen vollständig richtig.
- **Depression** erreicht bei R16 vor der Änderung 32,84 % gegenüber
  12,70 % bei Off. Beide neuen Werte stimmen in 25,42 % gegenüber
  42,45 % bei Off. Der bessere Abruf vor der Änderung allein genügt
  für die vollständige Aufgabe nicht.

In der Kantenstichprobe beider lokalen Regeln tritt bei allen drei
Bedingungen keine Grenzüberschreitung auf. Beide verändern schon
die anfängliche Spur. Ihr RMS vor Ablenkung beträgt 0,01630 bei
Agreement und 0,01926 bei Depression gegenüber 0,04540 bei Off.
Die geringere spätere Abweichung kann deshalb auch eine insgesamt
schwächere Spur widerspiegeln.

## 3. Was geschieht, wenn die Hemmung vor der Änderung entfällt?

Nach Sichtung der ersten Messwerte haben wir einen **explorativen
Eingriff** ergänzt. Unmittelbar vor dem Ersatzpaar setzen wir einmalig
nur den Depressionszustand auf null. Die synaptische Spur, die Aktivität
und der trainierte Kopf bleiben erhalten. Ab dem ersten Token des
Ersatzpaars baut sich die Depression wieder auf. Die ursprüngliche
Abfrage läuft auf einer unveränderten Kopie. Ihre Trefferzahl stimmt in
allen 750 Messzeilen mit der Referenz überein.

| Bedingung | Hemmung | Beide neuen Werte richtig | Alle übrigen Werte erhalten | Alle zwölf Antworten richtig |
|---|---|---:|---:|---:|
| Sofort | Unverändert | 43,28 % | 70,25 % | 26,03 % |
| Sofort | Zurückgesetzt | 89,33 % | 55,56 % | 43,98 % |
| R1 bei 64 | Unverändert | 31,70 % | 61,14 % | 17,15 % |
| R1 bei 64 | Zurückgesetzt | 87,05 % | 44,47 % | 35,25 % |
| R16 bei 64 | Unverändert | 25,42 % | 25,08 % | 3,29 % |
| R16 bei 64 | Zurückgesetzt | 66,37 % | 21,42 % | 8,68 % |

Die sofortige Diagnose enthält 28.800 Fälle pro Bedingung, da wir
identische Folgen der Länge null nur einmal zählen. Bei Länge 64
sind es jeweils 345.600. Für beide Füllbedingungen steigen die
vollständigen Treffer bei allen zehn Graphen. Unter R16 werden 30.013
Fälle vollständig gelöst, zuvor waren es 11.353. Gleichzeitig gehen
häufiger bisher richtige Antworten auf andere Schlüssel verloren.

Der Eingriff zeigt, dass die vor der Ersetzung aufgebaute Hemmung
die Übernahme neuer Werte erschwert. Er erfordert die genaue Kenntnis
des Ersetzungszeitpunkts. Das Netz hat diesen Zeitpunkt im Versuch
nicht selbst erkannt. Die 8,68 % sind daher ein Diagnosewert und
zählen nicht zum vorab festgelegten Vergleich.

## Implementierung und Mathematik

Die [Runtime](https://github.com/SirGator/NERVA/blob/af5616a/src/runtime/iterative/execution.rs)
wendet die Regel auf den vom vorhandenen Gatter berechneten Beitrag
$u$ jeder Synapse an. Bei Depression speichert die Kante einen
zusätzlichen FP32-Wert $d$, der bei null beginnt. Die aktuelle
Übertragung liest weiterhin die vorherige Spur. Am Tokenende wird
geschrieben und der Zustand für den nächsten Schreibschritt berechnet.

$$
v=(1-d)u,\qquad
s'=\mathrm{clip}(0.9995s+v,-0.9,0.9),\qquad
d'=\frac{15}{16}\left(d+(1-d)\frac{|u|}{0.01+|u|}\right).
$$

[Lean](https://github.com/SirGator/NERVA_Math/blob/b2af7cb/Token/Memory/SynapticTrace.lean)
beweist für die reelle Regel die Grenzen $0\le d\le 15/16$ und
$|u|/16\le |v|\le |u|$. Nach $n$ Schreibschritten mit $u=0$ bleibt
$(15/16)^n d$ übrig. Bei identischer Ausgangsspur und gleichem $u$
ist der Abstand der begrenzten Folgespuren für zwei Zustände $d_1,d_2$
höchstens $|d_1-d_2|\,|u|$. Die spätere rekurrente Aktivität kann
wieder andere Beiträge erzeugen. Das Ergebnis gilt lokal und enthält
keine Aussage zur Abrufqualität.

In NERVA Token wird die Option einmal am Gatter gewählt.

```rust
use nerva_token::{SynapticWriteGate, WriteDamping};

let gate = SynapticWriteGate::new([-0.5, 12.0, 9.0, 8.0])?
    .with_damping(WriteDamping::Depression);
let step = model.forward_with_gated_trace(token, 0.9995, gate)?;
```

Der Standard bleibt `Off`. Für 2.048 Kanten benötigt die aktive
Depression zusätzlich 8.192 Byte an Zustandswerten, zuzüglich
Verwaltung und eventueller Kopien. Die Größe hängt vom Graphen ab.
Reine Abfragen verändern $d$ nicht. Ein neuronaler Reset erhält
Spur und Depression. `clear_synaptic_trace` löscht beide. Beim Wechsel
der Schreibregel oder ihrer Koeffizienten beginnt die Depression neu.
Die neuen Regeln betreffen kontinuierliche Vorwärtsberechnungen.
Es gibt keinen neuen Gradientenpfad durch die Schreibzustände.

## Schlussfolgerung

Die starke Variante der Annahme, dass regelmäßige Wiederholung die
gesamte Schreibmenge erhöht, erhält hier keine Unterstützung. Die
Daten sprechen für eine stärkere gleichgerichtete Akkumulation.
Die beobachtete Sättigung allein erklärt die Leistung nicht.
Die getesteten lokalen Regeln können schon während des Einlesens die
Darstellung verändern. Ein Vergleich bei identischer Anfangsspur
würde diese Effekte weiter trennen.

Der nächste Test sollte prüfen, ob eine lokale Reaktion auf einen
Wechsel der Aktivitätsmuster die Hemmung selektiv lösen kann.
Dafür muss das Netz echte Änderungen von weiteren Wiederholungen
unterscheiden, ohne den Ersetzungszeitpunkt mitgeteilt zu bekommen.
Auch die bisherigen Werte müssen erhalten bleiben.

Die Messung betrifft vier Schlüssel und drei Werte. Geänderte
Endbelegungen können mit Trainingsbelegungen überlappen. Ein
[Integrationstest](../../tests/synaptic_trace.rs) prüft 16 frei
erzeugte Schritte auf Reproduzierbarkeit und die Wirkung der Regeln.
Die Sprachqualität wurde nicht gemessen.

## Reproduktion

Token `77cfb5d`, NERVA `af5616a`, NERVA_Math `b2af7cb`, CPU,
Rust 1.101.0 und Python 3.14.10. Die Hauptmessung und die
Zusatzdiagnose wurden bytegleich wiederholt. Bash im Token-Repository
mit NERVA als Nachbarverzeichnis.

```bash
set -eo pipefail
out=$(mktemp -d)
mkdir -p "$out"/{cells,traces,release}
export out
tools=docs/benchmarks/tools
cargo build --locked --release --example key_value_recall
printf '%s\n' {6101..6110}-{Off,Half,Agreement,Depression} | xargs -P 8 -n 1 sh -ec '
  target/release/examples/key_value_recall --h70-repetition \
    "${1%-*}" "${1#*-}" "$out/traces/$1.tsv" > "$out/cells/$1.tsv"' _
printf '%s\n' {6101..6110} | xargs -P 8 -n 1 sh -ec '
  target/release/examples/key_value_recall --h70-release "$1" > "$out/release/$1.tsv"' _
python3 -B "$tools/h70_repetition_report.py" --combine "$out"/cells/*.tsv > "$out/repetition.tsv"
python3 -B "$tools/h70_accumulation_report.py" --combine "$out"/traces/*.tsv > "$out/accumulation.tsv"
python3 -B "$tools/h70_release_report.py" --combine --reference "$out/repetition.tsv" \
  "$out"/release/*.tsv > "$out/release.tsv"
for name in repetition accumulation release
do
  cmp "$out/$name.tsv" "docs/benchmarks/h70-$name.tsv"
  python3 -B "$tools/h70_${name}_report.py" "$out/$name.tsv"
done
cargo test --locked --release --features checkpoint --all-targets
python3 -B -m unittest discover -s "$tools" -p 'test_h70*.py'
```

Die [Grafik](tools/h70_repetition_plot.py) lässt sich optional mit
Matplotlib 3.11.2 über `python3 -B docs/benchmarks/tools/h70_repetition_plot.py`
aus den beiden Haupttabellen erzeugen.
