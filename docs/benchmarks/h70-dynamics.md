# H70-I · Selektiver Abruf aus lokaler Dynamik

**Nach 64 Fülltokens hilft der zeitliche Verlauf gegenüber der
momentanen Variante ein wenig. Offenes Lesen bleibt besser.**
Mit den angepassten Zuständen waren 10.881 von
38.400 Änderungen vollständig richtig, mit der momentanen Variante
10.595 und bei offenem Lesen 11.241. Die vorab festgelegten
Mindestverbesserungen wurden verfehlt.

[Vorabplan und Gleichungen](h70-dynamics-protocol.md) ·
[Parametersuche](h70-dynamics-fit.tsv) · [Validierung](h70-dynamics-validation.tsv) ·
[1.200 Testzeilen](h70-dynamics.tsv) · [Auswertung](tools/h70_dynamics_report.py)

## Welche Auswahl trifft das Netz selbst?

Die [kontinuierliche Runtime](https://github.com/SirGator/NERVA/blob/fbe3172/src/runtime/iterative/transmission.rs)
nutzt die vorhandene Rückkopplung, die Kanalpolaritäten und das in
allen Armen gleiche Soft-Routing. Die Freisetzungs- und Chemiemodelle
der ereignisgetriebenen Simulation haben eine eigene Zeitbasis.
Für den Tokenpfad wurden folgende funktionale Übergänge ergänzt.

| Mechanismus | Lokale Wirkung |
|---|---|
| C · Präsynaptische Hemmung | Ein Neuron mittelt den Betrag der Aktivität seiner hemmenden Eingänge über die Zeit. Das dämpft seine ausgehende Übertragung. |
| D · Rezeptor | Pro Synapse wächst ein vorübergehender Zustand mit der Aktivität der Quelle und des Ziels. Er verstärkt die Übertragung. |
| E · Modulation | Eine Zielzelle integriert die Differenz zwischen der mittleren Eingangsaktivität und ihrem eigenen Aktivitätsbetrag. |
| F · Konkurrenz | Eine von benachbarten Aktivitäten abhängige Schwelle schwächt die rekurrente Summe vor dem externen Antrieb ab. |

Die drei Zustände beginnen bei null, entwickeln sich pro internem
Schritt weiter und beeinflussen die nächste Aktivität. Sie verändern
die Übertragung des gesamten Signals einschließlich der Spur. Die
Konkurrenz wirkt danach auf die Zielzelle. Die Stärken werden einmal
pro Variante festgelegt. Es gibt keine Tokenrollen im Mechanismus,
keinen zusätzlichen Wertspeicher und keine externe Leseentscheidung
pro Kante. Nur der Vergleichsarm B setzt das explizite Lesegatter ein.

Die [Versuchsanordnung](../../examples/key_value_recall/edge_dynamics.rs)
aktiviert die Intervention beim Abruf. Bis zum Schlussmarker werden
dieselben vier Zuordnungen mit der Schreibregel aus F verarbeitet.
Für jeden Schlüssel beginnt die Abfrage mit derselben gespeicherten
Spur, ruhenden Neuronen und vier rekurrenten Schritten. Währenddessen
bleibt die Spur unverändert. Damit messen wir, was sich aus einer
gegebenen Spur auslesen lässt. Die Zustände können in diesem Versuch
keine zusätzliche Information durch die Ablenkungsphase tragen.

## Auswahl und gemeinsame Anpassung

Wir prüften die vier Einzelarme und alle elf Kombinationen mit
Stärken von 0,5. Unter den Kombinationen erzielten **Hemmung und
Rezeptordynamik** gemeinsam die kleinste mittlere negative
Log-Likelihood (NLL) auf den sechs Suchinitialisierungen. Der
Einzelarm D lag dort bereits geringfügig vor dieser Kombination.

Zwei weitere Suchrunden passten beide Stärken gleichzeitig an.
Für jede Parameterwahl wurde ein neuer linearer Ridge-Lesekopf
trainiert. Die neuronalen Grundgewichte blieben fest. Insgesamt
umfasste die [Suche](tools/h70_fit_dynamics.py) 25 Kandidaten
mit je sechs Initialisierungen.

| Arm | Einstellung | Mittlere NLL bei Suche | Mittlere NLL auf sechs weiteren Initialisierungen |
|---|---|---:|---:|
| A | Offen | 0,335269 | 0,362892 |
| B | [Bisheriges Lesegatter](h70-multigraph.md) | 0,335273 | 0,362895 |
| C | Hemmung 0,5 | 0,335436 | 0,362843 |
| D | Rezeptor 0,5 | 0,333014 | 0,360388 |
| E | Modulation 0,5 | 0,340424 | 0,368190 |
| F | Konkurrenz 0,5 | 1,162995 | 1,162976 |
| G | C und D je 0,5 | 0,333141 | 0,360287 |
| H | C = 0,125 und D = 0,875 | 0,332470 | 0,360538 |
| Instant | Wie H mit momentanen Gleichgewichtswerten | – | 0,362071 |

Kleinere NLL ist besser. Auf den sechs weiteren Initialisierungen
verbessert H die NLL gegenüber A in fünf und gegenüber Instant in
allen sechs Fällen. Der Mittelwert von G liegt knapp vor H. Bei
der Übertragung änderten wir weder die Stärken noch die Auswahl.

## Vollständige Treffer im Abschlusstest

Wir prüfen zehn neue Initialisierungen derselben zyklischen Topologie.
Jede sieht dieselben vier neuen Füllfolgen. Ein Fall zählt nur, wenn
vier Antworten vor der Änderung und jeweils alle vier Antworten nach
beiden möglichen Ersetzungen stimmen. Jeder Arm hat einen eigenen
auf den Trainingsbelegungen angepassten Kopf. Erased übernimmt den
Kopf von H. Die 15 Testbelegungen und 16 Reihenfolgen sind wie in
[H70-H](h70-multigraph.md) vom Kopftraining getrennt. Geänderte
Endbelegungen können mit dem Training überlappen.

Vollständige Treffer in Prozent, jeweils von 38.400 Fällen. Die vier
Füllfolgen sind bei Länge null identisch. Mehrere Fälle teilen
Präfixe. Die Entscheidung erfolgt auf Ebene der Initialisierungen.

| Arm | Sofort | 16 Tokens | 64 Tokens |
|---|---:|---:|---:|
| A · Offen | 53,79 | 46,19 | 29,27 |
| B · Bisheriges Lesegatter | 53,79 | 46,19 | 29,27 |
| C · Hemmung | 53,75 | 46,19 | 29,18 |
| D · Rezeptor | 53,68 | 46,27 | 28,81 |
| E · Modulation | 53,30 | 45,86 | 28,65 |
| F · Konkurrenz | 0,00 | 0,00 | 0,00 |
| G · Hemmung und Rezeptor | 53,72 | 46,18 | 28,74 |
| H · Gemeinsam angepasst | 53,72 | 46,30 | 28,34 |
| Instant · Ohne eigenen Verlauf | 53,84 | 45,91 | 27,59 |
| Erased · Spur gelöscht | 0,00 | 0,00 | 0,00 |

### Entscheidungen nach dem Vorabplan

| Vergleich bei 64 Fülltokens | Mittlere Differenz in Prozentpunkten | Initialisierungen mit besserer Quote | Vollständiges Kriterium erfüllt |
|---|---:|---:|---:|
| H gegenüber A | −0,94 | 2/10 | 0/10 |
| H gegenüber Instant | +0,74 | 9/10 | 0/10 |
| G gegenüber dem jeweils besten Einzelarm | −0,71 | 1/10 | 0/10 |
| H gegenüber G | −0,41 | 3/10 | 0/10 |

Pro Kriterium waren mindestens acht von zehn Initialisierungen
gefordert. Der erste Vergleich verlangt fünf Punkte gegenüber A
und B sowie den Erhalt der kurzen Längen. Die übrigen verlangen
jeweils mindestens zwei Punkte. Der größte beobachtete Vorteil
von H gegenüber Instant auf einer Initialisierung beträgt 1,64
Punkte. G muss alle vier Einzelarme auf derselben Initialisierung
übertreffen.

Die Interpretation hängt von der Zielgröße ab. Auf den neuen
Initialisierungen hilft der Verlauf gegenüber der momentanen
Variante meist ein wenig. Die Verbesserung des mittleren
Validierungsfehlers gegenüber A überträgt sich jedoch nicht auf
die vollständige Änderung nach 64 Tokens. Auch für jede der
vier Füllfolgen separat liegt H dort unter A.

## Warum fiel die Konkurrenz so stark ab?

Bei F = 0,5 blieb keine Änderung vollständig richtig. Die Schwelle
wird aus den Beträgen der Quellaktivitäten gebildet. Die rekurrente
Summe kann wegen Gewichtung, Routing und gegenseitiger Aufhebung der
Beiträge wesentlich kleiner sein. Dann unterdrückt die Schwelle auch
Informationen, die für die Antwort wichtig sind.

Die [zusätzliche Diagnose](h70-dynamics-controls-protocol.md) prüft
dies auf den sechs Validierungsinitialisierungen. Wir vergleichen nach
64 Ablenkungen insgesamt 1.152 neuronale Antwortvektoren vor der
Änderung mit den Antworten nach Löschung der Spur. Je kleiner die
quadratische Mittelabweichung (RMS), desto ähnlicher die neuronalen
Ausgaben mit und ohne Spur. Die NLL bezieht sich wie zuvor auf
alle drei Längen und Antwortarten.

| Schwelle F | Mittlere NLL | Identische Antwortvektoren | RMS |
|---:|---:|---:|---:|
| 0 | 0,362892 | 0 | 0,007842 |
| 1/1024 | 0,366842 | 0 | 0,007810 |
| 1/256 | 0,372131 | 0 | 0,007718 |
| 1/64 | 0,374584 | 0 | 0,007381 |
| 1/16 | 0,482460 | 0 | 0,006380 |
| 1/8 | 0,607124 | 0 | 0,005203 |
| 1/4 | 1,068487 | 0 | 0,002905 |
| 1/2 | 1,162976 | 900 | 0,000149 |

Bei der ursprünglichen Schwelle war die Spur in 78,13 % der Antworten
anhand des Ausgabevektors nicht mehr unterscheidbar. Kleinere Schwellen
ließen mehr von ihrer Wirkung übrig. Keine der geprüften positiven
Schwellen verbesserte die mittlere NLL. Diese Aussage betrifft die
gewählte Form der Konkurrenz.

Die [66 Kontrollmessungen](h70-dynamics-controls.tsv) enthalten außerdem
Einzelarme mit den angepassten Stärken. Die NLL liegt für Hemmung
allein bei 0,362878 und für den Rezeptor allein bei 0,360573.
Beide zusammen erreichen 0,360538. Auf diesen sechs Initialisierungen
erklärt die Rezeptordynamik somit fast die gesamte mittlere Verbesserung
gegenüber offenem Lesen. Ein belastbarer Vorteil des Zusammenspiels
bleibt offen.

## Mathematische und technische Grenzen

Der [Lean-Beweis](https://github.com/SirGator/NERVA_Math/blob/074e0ae/Token/Memory/SynapticTrace.lean)
zeigt in reeller Arithmetik, dass die Hemmung und der Rezeptorzustand
in [0, 1] und die Modulation in [−1, 1] bleiben. Der Multiplikator
einschließlich der Spur liegt zwischen 0 und 7,6. Die Konkurrenz vergrößert
den Betrag der rekurrenten Summe nie. Bei **identischen lokalen Eingaben**
schrumpfen Unterschiede der Anfangszustände nach n Schritten um
die Faktoren (1/2)ⁿ für Hemmung und Rezeptor bzw. (3/4)ⁿ für
Modulation. Rückkopplung kann die Eingaben selbst verändern.
Eine Stabilitätsgarantie für das gesamte Netz folgt daraus nicht.

Die optionale Runtime benötigt in einer aktiven Ausführung einen
FP32-Wert pro Kante und drei pro Neuron. Das sind 9.728 Byte bei
2.048 Kanten und 128 Neuronen zuzüglich Verwaltung, Arbeitskopie
und eventueller Wiedergabepunkte. Der Bedarf wächst bei festem Graphen
nicht mit der Tokenzahl. Die [Token-API](../../src/model.rs) erlaubt
auch fortlaufende Ausführung. Ein [Test mit 16 frei erzeugten Schritten](../../tests/synaptic_trace.rs)
prüft Reproduzierbarkeit und die Wirkung unterschiedlicher
Zustandsregeln. Freie Sprachqualität wurde hier nicht gemessen.

Die Implementierung unterstützt kontinuierliche Vorwärtsberechnung.
Die Anpassung erfolgte per direkter Suche und Regression. Für die neuen
Zustände gibt es keinen Gradientenpfad durch die Zeit. Die vorhandene
analytische Stabilitätsabschätzung und der kompakte Rückwärtslauf
lehnen die aktivierte Option ab. Die CUDA-Konfiguration wurde kompiliert.
Alle Messungen liefen auf der CPU.

## Konsequenz

Offenes Lesen bleibt die Referenz. Für die nächste Untersuchung ist
die Unterscheidung zwischen Störungen beim Einschreiben und Verlusten
beim Abrufen wichtig. Hier begann jede Anfrage aus Ruhe. Die Wirkung
der Reihenfolge **während** des Schreibens aus [H70-H](h70-multigraph.md)
lässt sich mit den vier Schritten danach nur begrenzt untersuchen.

[H70-J](h70-continuous.md) verfolgt dieselbe Kombination über den
gesamten Tokenstrom und prüft, wie sich das Schreiben während der
Ablenkung auf die spätere Auslesbarkeit auswirkt.

## Reproduktion

Token `f149ef2`, NERVA `fbe3172`, NERVA_Math `074e0ae`, Rust 1.101.0,
Python 3.14.10. Suche, Validierung, Hauptversuch und Kontrollen wurden
in einem zweiten Lauf bytegleich reproduziert. Bash im Token-Repository
mit NERVA als Nachbarverzeichnis.

```bash
set -eo pipefail
out=$(mktemp -d)
mkdir -p "$out/cells"
tools=docs/benchmarks/tools
bin=target/release/examples/key_value_recall
cargo build --locked --release --example key_value_recall
python3 -B "$tools/h70_fit_dynamics.py" > "$out/fit.tsv"
cmp "$out/fit.tsv" docs/benchmarks/h70-dynamics-fit.tsv
python3 -B "$tools/h70_fit_dynamics.py" --validate 0.125 0.875 0 0 > "$out/validation.tsv"
cmp "$out/validation.tsv" docs/benchmarks/h70-dynamics-validation.tsv
for seed in {1801..1810}
do
  for arm in A B C D E F G H Instant
  do
    strengths=()
    if [[ "$arm" == G || "$arm" == H || "$arm" == Instant ]]; then
      strengths=(0.125 0.875 0 0)
    fi
    "$bin" --h70-dynamics "$seed" "$arm" "${strengths[@]}" > "$out/cells/$seed-$arm.tsv"
  done
done
python3 -B "$tools/h70_dynamics_report.py" --combine "$out"/cells/*.tsv > "$out/results.tsv"
cmp "$out/results.tsv" docs/benchmarks/h70-dynamics.tsv
python3 -B "$tools/h70_dynamics_report.py" "$out/results.tsv"
{
  printf 'seed\tC\tD\tE\tF\tnll\tqueries\tequal\trms\n'
  for seed in {1751..1756}
  do
    "$bin" --h70-dynamics-controls "$seed"
  done
} > "$out/controls.tsv"
cmp "$out/controls.tsv" docs/benchmarks/h70-dynamics-controls.tsv
```
