# H70-B · Direkter Abruf aus temporären Kantenspuren

**9 von 10 Initialisierungen bestehen das Kriterium für Restabruf.**
Nach 1.024 ablenkenden Tokens und vollständigem Reset der neuronalen
Aktivität gelangen 9.222 von 9.600 Abfragen. Bei zusätzlicher Löschung
der Spuren gelangen 3.200, und kein einziges Schreibpaar war korrekt.
Die stärkere Forderung nach höchstens fünf Prozentpunkten Resetverlust
auf beiden Paarmaßen erfüllen 7/10. Dafür waren 8/10 gefordert.

[Festgelegter Versuch](h70-edge-protocol.md) ·
[650 Messzeilen](h70-edge.tsv) · [Prüfung](tools/h70_edge_report.py) ·
[Kantenspur und Abfrage](../../examples/key_value_recall/edges.rs) ·
[Linearer Kopf](../../examples/key_value_recall/edge_readout.rs)

[H70-B2](h70-stream.md) prüft gelernte Schreibentscheidungen bei
eingestreuten Vorgaben und einer zusätzlichen Aktivitätsunterbrechung.

## Was die Ausgabe tragen kann

Der Versuch vom 26. Dezember 2026 verwendet den regulären kontinuierlichen
NERVA-Token-Graphen mit 128 Neuronen und 2.048 gerichteten Verbindungen.
Ein experimenteller Faktor je Verbindung verändert ihre wirksame
Gewichtsstärke nur beim Abruf. Die Kopie mit geänderten Gewichten lebt
für die Anfrage. Der Grundgraph bleibt eingefroren. Ein gemeinsam für
alle Schlüssel trainierter linearer Kopf liest anschließend alle
128 Neuronen. Er erhält weder die Spur noch den Schlüssel als eigenes
Eingabefeld. Vier Anfragen gehen unabhängig aus demselben Präfix hervor.

Die Angabe der vier Schreibmomente, dieselben Schlüsselsymbole beim
Schreiben und Lesen sowie die Auswahl unter drei Werten erleichtern die
Aufgabe. Die Auswertung ist ein Mechanismusversuch auf synthetischen
Daten. Die Zahl der Testbelegungen beträgt 15, die der unbekannten
Schreibreihenfolgen 16. Die resultierenden Abfragen pro Modell teilen
Belegungen und Füllfolgen. Die Wiederholungen mit zehn Graphen prüfen
die Abhängigkeit von der Initialisierung.

## Eingriffe bei 1.024 Fülltokens

Alle Arme ab der Zeile „Nur Kantenspur“ beginnen den Abruf mit
zurückgesetzten neuronalen Zuständen. Die langsame Retention beträgt
0,9995 pro Token. Jeder Paarzähler verlangt zwei richtige Antworten.

| Zustand bzw. Eingriff | Einzelne / 9.600 | Abfragepaare / 9.920 | Schreibpaare / 1.280 |
|---|---:|---:|---:|
| Rekurrenz und langsame Spur | 9.502 | 9.706 | 1.232 |
| Nur Rekurrenz | 3.088 | 784 | 0 |
| Nur Kantenspur, langsam | 9.222 | 9.082 | 1.109 |
| Beide gelöscht | 3.200 | 816 | 0 |
| Spur zwischen Kanten vertauscht | 3.432 | 1.368 | 31 |
| Fülltokens dürfen ebenfalls schreiben | 3.184 | 1.040 | 0 |
| Ein interner Schritt | 3.056 | 784 | 0 |
| 496 inhibitorische Kanten deaktiviert | 9.233 | 9.101 | 1.136 |
| 496 exzitatorische Kanten deaktiviert | 3.849 | 1.584 | 64 |

Der Ausfall nach Vertauschen der Spuren zeigt die Bedeutung ihrer
Zuordnung zur jeweiligen Kante. Das Öffnen des Gates während der
Ablenkung beseitigt bei gleicher langsamer Retention alle korrekten
Schreibpaare. Die erste Weiterleitung aus Ruhe enthält in sämtlichen
geprüften Fällen exakt dieselben Neuronenwerte mit und ohne Spur.
Ab dem zweiten Schritt können die aktivierten Quellen die Übertragung
verändern.

**Hemmung.** 0/10 Seeds erfüllen das spezifische Verlustkriterium.
Geprüft wurde die Quellpolarität beim Abruf mit festem Kopf. Der
Schreibterm verwendet weiterhin die Polarität. Unterschiedliche
Zielverteilungen, Gewichtsbeträge und ein an den intakten Graphen
angepasster Ausgabekopf begrenzen den Vergleich beider Läsionen.

## Zeitskalen nach dem Aktivitätsreset

Die Tabelle zählt vollständig korrekte Schreibpaare von je 1.280.
Die Mischung ordnet der Hälfte der Kanten die schnelle und der
anderen Hälfte die langsame Zeitskala zu. Der Speicherbedarf ist für
alle fünf Varianten gleich.

| Retention | 0 | 16 | 64 | 256 | 1.024 |
|---|---:|---:|---:|---:|---:|
| 0,98 | 1.280 | 1.209 | 355 | 16 | 0 |
| 0,98975 | 1.280 | 1.280 | 956 | 96 | 0 |
| Gemischt | 1.280 | 1.206 | 757 | 466 | 367 |
| 0,9995 | 1.280 | 1.280 | 1.280 | 1.280 | 1.109 |
| 1 | 1.280 | 1.280 | 1.280 | 1.280 | 1.280 |

0/10 Seeds zeigen den geforderten Vorteil der Mischung gegenüber der
besten einheitlichen Skala. Retention 1 erreicht hier das Maximum.
Alle gespeicherten Werte sind gleich wichtig, und die Ablenkungen
dürfen im Skalenvergleich keine Werte ersetzen. Der Versuch belohnt
also die vollständige Bewahrung aller vier Einträge. Der Nutzen des
Vergessens bei veränderlichen Aufgaben bleibt offen.

### Mathematische Einordnung

Bei gesperrtem Schreiben und 0 ≤ ρ ≤ 1 ist nach d Fülltokens in
reeller Arithmetik s(d) = ρᵈ s(0) für eine einheitliche Skala. Der
Clip bleibt inaktiv. Damit bleibt bei ρ > 0 die Richtung einer
von null verschiedenen Spur erhalten. Nach 1.024 Schritten verbleiben
bei ρ = 0,9995 rund 59,92 % der Amplitude, bei ρ = 0,98 rund
1,04 × 10⁻⁹. Auch mit unveränderter Richtung kann ein fester
Ausgabekopf seine Entscheidungsgrenze unterschreiten. Bei einer
Mischung ändert sich zusätzlich die Richtung. Der Graph arbeitet mit
FP32 und rundungsbedingte Abweichungen sind möglich.

**Ressourcen.** Ein Zustand enthält 2.048 FP32-Spuren (8.192 Byte),
für die Kopplung beim Schreiben kommt ein vorheriger Aktivitätsvektor
mit 128 FP32-Werten hinzu. Die vier internen Schritte lesen pro Token
bis zu 8.192 Kantenbeiträge. Das Experiment verwendet mehrere getrennte
Kontrollkopien sowie temporäre Graphkopien. Die Bytezahl der Spur ist
kein Maß für den Speicherverbrauch des ganzen Versuchs. Die Laufzeit
wächst mit der Anzahl verarbeiteter Tokens.

## Wiederholung

Die native Variante hält den Faktor in der kontinuierlichen
Framework-Sitzung und verwendet ihn direkt bei der Aggregation.
Mit NERVA `99b2028` stimmen alle 650 Messzeilen bytegleich mit
dem ursprünglichen Versuch überein. Das Beispiel schreibt die
Versuchsspur weiterhin nach dem festgelegten H70-B-Protokoll.

Token `22b90a8`, NERVA `ff9e408`, Rust 1.101.0, CPU.

```bash
cargo build --locked --release --features checkpoint --example key_value_recall
mkdir -p target/h70
for seed in 601 607 613 617 619 631 641 643 647 653
do
  target/release/examples/key_value_recall --h70-edges "$seed" > "target/h70/edge-$seed.tsv" || exit 1
done
python3 docs/benchmarks/tools/h70_edge_report.py --combine target/h70/edge-*.tsv > target/h70/edges.tsv
cmp target/h70/edges.tsv docs/benchmarks/h70-edge.tsv
python3 docs/benchmarks/tools/h70_edge_report.py target/h70/edges.tsv
```
