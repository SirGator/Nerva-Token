# Den Störtext hinter die benötigte Angabe setzen

Beide Graphen verfehlen das [Entwicklungsziel](dialog-cutpoints-protocol.md).
Nach zwei Zwischensätzen entsteht in **0 und 3 von 16** Fällen für
beide Nummern die richtige Antwort. Gefordert waren mindestens acht.
Die zweite Bedingung, mindestens zwölf vollständige Paare für den
zuletzt genannten Namen, erreichen beide.

## Antworten bei gleicher Eingabe bis auf einen Hinweis

Jeweils vollständige Paare von 16. In jeder Zelle steht zuerst die
frühe Ziffer, dann der frühere Name und zuletzt der aktuelle Name.
Die erste und dritte Spalte wiederholen die
[Kontrollen](dialog-interruption.md). Die zweite und vierte verschieben
den Zusatztext nur in den 960 dafür vorgesehenen Trainingsfragen.

| Zwischensätze | Vorne | Innen | Vorne mit Hemmung | Innen mit Hemmung |
|---:|---:|---:|---:|---:|
| 0 |16 / 2 / 14|16 / 5 / 16|16 / 1 / 15|16 / 4 / 14|
| 1 |0 / 0 / 16|7 / 0 / 16|0 / 0 / 16|6 / 0 / 16|
| 2 |0 / 0 / 16|0 / 0 / 16|0 / 0 / 16|3 / 0 / 16|
| 4 |0 / 0 / 16|3 / 0 / 16|0 / 0 / 16|0 / 0 / 16|
| 8 |0 / 0 / 16|3 / 0 / 16|0 / 0 / 16|0 / 0 / 16|

Die Position im Training hilft bei einem sehr kurzen Abstand.
Bei zwei Sätzen erhält der Graph mit Hemmung für die einzelnen
Nummern 15 richtige Antworten von 32. In nur drei Paaren stimmen
beide Seiten. Die Umkehr bei vier Sätzen zeigt, dass sich aus einer
festen Folge von Störsätzen keine allgemeine Zerfallskurve ableiten
lässt. Bei früheren Namen ergibt sich nach einer Unterbrechung
kein einziges vollständiges Paar.

## Nebenwirkungen auf die übrigen Aufgaben

| Lauf | Neue Kombination / 786 | Wortlaut / 738 | Aus Ruhe / 160 | Nach 1.024 Tokens Text / 160 | Nach 1.024 Tokens Wiederholung / 160 |
|---|---:|---:|---:|---:|---:|
| Vorne |520|109|121|59|0|
| Innen |536|119|128|59|0|
| Vorne mit Hemmung |513|90|125|125|123|
| Innen mit Hemmung |508|129|123|123|116|

Die [Kontrollen](dialog-background.md) und die neuen Läufe verfügen
je über 1.503.376 Übergänge, 255.000 überwachte Ziele, 4.608 Updates
und denselben anfänglichen Graphen 16452. Die Eingabeposition ist
ausschließlich ein Merkmal des Übungsmaterials. Keine
Positionsinformation fließt beim Antworten ins Modell ein.

| Neuer Lauf | Training CUDA s | RSS KiB | GPU Stichprobe MiB | Paare CPU s / RSS KiB | Vorangestellter Text CPU s / RSS KiB |
|---|---:|---:|---:|---:|---:|
| Innen |320,80|421.480|394|35,95 / 67.356|63,78 / 67.048|
| Innen mit Hemmung |327,52|420.744|362|39,50 / 67.352|70,41 / 66.948|

Die [Hauptmessung](dialog-cutpoints.json.gz) umfasst Training,
Entwicklungsantworten und je 480 vollständige freie Ausgaben. Für
die zusätzliche Kontrolle [ohne](dialog-history/cut-history.json.gz)
und [mit Hemmung](dialog-history/cut-combined.json.gz) wurde die
bereits vor der neuen Trainingsoption vorhandene CPU-Ausführung
verwendet. Die Prüfsummen der beiden Graphen stimmen mit der
Hauptmessung überein.

~~~sh
tools=docs/benchmarks/tools
python3 -B "$tools/dialog_cutpoints.py" docs/benchmarks/dialog-cutpoints.json.gz
for graph in cut-history cut-combined
do
  python3 -B "$tools/dialog_history.py" "docs/benchmarks/dialog-history/$graph.json.gz"
done
~~~
