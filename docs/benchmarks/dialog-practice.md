# Übung und Transfer bei deutschen Kurzantworten

Das [erste Positionsproblem](dialog-position.md) lässt sich an vielen
Beispielen durch eine Vorliebe für das zuletzt genannte Wort teilweise
lösen. Hier lernt derselbe Graph acht Arten von Aufgaben gleichzeitig.
Der Test verwendet freie Fortsetzungen ohne Antwortauswahl.

## Trennung der Daten

* 6.130 Trainingsbeispiele einschließlich der 1.792 Positionsfragen.
  Alle Ziele sind selbst erzeugt und nachprüfbar. Weder externe
  Modellantworten noch die Aufgaben der [Assistentenprüfung](assistant-protocol.md)
  fließen ins Training ein.
* 786 neue Kombinationen vertrauter Begriffe und Anweisungen. Dazu
  gehören alle 128 Positionsfragen. 738 weitere Fragen wechseln den
  Wortlaut, teilweise auch die Kombination. Die sprachliche Prüfung
  hat eine andere Verteilung und keine eigene Gruppe Python-Ausgaben.
* 402 per festem Hash ausgewählte Trainingsbeispiele kontrollieren das
  Erlernen der Übungsaufgaben. Alle drei Gruppen sind Entwicklungsdaten.
  Die Vergleiche dienen der Fehlersuche. Jede Frage startet mit frischem
  Zustand. Es zählen exakter Text und Abschlusssymbol innerhalb von
  32 Tokens. Falsche Formate, Abbrüche und ungültiges UTF-8 zählen als Fehler.

## Zwei erste Einstellungen

Die [direkte Architektur](../neural-dialog.md) startet mit 770 Eingabe-,
770 Ausgabe- und 160 inneren Neuronen sowie 68.650 Synapsen.
Grad 40, Batch 16, höchstens 512 Bytepaar-Zusammenführungen,
Lernrate 0,008, Seed 16452. In zwölf Durchgängen fallen 951.144
Übergänge, 255.000 überwachte Ziele und 4.608 Updates an. 32 neue
Zellen, 64 Relaiskontakte, 768 zusätzliche Synapsen und 96 entfernte
Kontakte ergeben zuletzt 1.732 Neuronen und 69.386 Synapsen.

| Prüfung | Umfang | 3 Schritte, m 0,65 | 2 Schritte, m 0,85 |
|---|---:|---:|---:|
| Trainingsstichprobe |402|181|180|
| Neue Kombinationen |786|392|367|
| davon Wortposition |128|75|88|
| Wortoperationen |288|254|199|
| Einzelangaben |48|20|20|
| JSON |48|0|0|
| Geänderte Angaben |48|12|25|
| Rechnen |70|9|8|
| Python-Ausgabe |60|18|18|
| Python-Ausdruck |96|4|9|
| Neue Formulierungen |738|178|55|

Beide Einstellungen ändern gleichzeitig die Schrittzahl und die
anfängliche Eigenrückkopplung `m` der inneren Zellen. Der Beitrag der
einzelnen Parameter bleibt offen. Beim zweiten Modell enden 20 von
786 Antworten am Limit und eine ist ungültig. Beim ersten beenden
alle 786 die Generierung mit dem Endesymbol.

Die [Feldprüfung](tools/dialog_fields.py) trennt Form und Inhalt.
Beim ersten Modell stimmen bei 46/48 JSON-Antworten Struktur und
Datentypen, bei 2 das Textfeld und bei 6 die Zahl. Beim zweiten
stimmen 20 Strukturen, 3 Textfelder und 2 Zahlen. In beiden Fällen
ist kein Datensatz vollständig richtig. Bei neuer Formulierung
liefert das erste Modell zwar 160/160 syntaktisch lesbare JSON-Werte,
aber kein passendes Schema.

## Unabhängige Assistentenprüfung

Das [Modell mit drei Schritten](assistant/practice-16452.json)
verarbeitet alle 66 Eingaben und erzielt **2 von 60 Punkten**.
Die beiden Treffer sind kurze Python-Ausgaben. Von den fünf
Kontextpaaren gelingt kein vollständiges. Eine Antwort wurde
abgeschnitten, eine weitere war ungültig. Die sechs freien Antworten
sind im Protokoll einsehbar und ohne Punktwert. Die [lokale
Qwen-Referenz](assistant-reference.md) erreicht 51 von 60.
Eine praktische Ablösung ist damit nicht belegt.

Das Modell belegt 4.537.406 Bytes. Die unabhängige Prüfung dauerte
auf der CPU 8,80 s bei maximal 66.924 KiB Prozess-RSS. Die zwei
Trainingsläufe auf der RTX 3060 mit CPU-Anteilen dauerten 250,40
und 159,91 s. Die höchste Prozess-RSS betrug 378.484 KiB, der
höchste GPU-Messwert 298 MiB (500 ms Raster). Der erste Lauf überlappte
teilweise mit der CPU-Referenzmessung. Laufzeiten sind daher nur
Größenordnungen.

## Reproduktion

~~~sh
tools=docs/benchmarks/tools
python3 -B "$tools/dialog_results.py" docs/benchmarks/dialog-practice.json.gz
python3 -B "$tools/dialog_fields.py" docs/benchmarks/dialog-practice.json.gz
python3 -B "$tools/assistant_eval.py" docs/benchmarks/assistant/*.json
python3 -B "$tools/dialog_practice.py" uebung
cargo build --locked --release --example neural_dialog --features checkpoint,cuda
python3 -B "$tools/dialog_train.py" uebung 12 16 512 160 40 3 0.008 16452 plastic -- --initial-memory 0.65
python3 -B "$tools/dialog_practice.py" uebung --device 0 --model uebung/*.nvt
python3 -B "$tools/dialog_results.py" uebung.gz --kind practice --collect uebung
python3 -B "$tools/assistant_run.py" regression.json direct wiederholung uebung/*.nvt
~~~

Das [Archiv](dialog-practice.json.gz) umfasst alle Kurven,
Antworten, Prüfsummen und Prozessmessungen der beiden Trainingsläufe.
Der Auswerter erzeugt Fragen und Ziele erneut und prüft beim Einlesen
Reihenfolge, Trennung, Antwortwertung, Trainingsdaten-Hash, Phasen
und Strukturkonstanz während des Fine-Tunings.

## Getrennte Variation der beiden Größen

Zwei [weitere Läufe](dialog-factor.json.gz) vervollständigen die
vier Kombinationen bei gleicher Trainingsmenge. Ein [längerer
Lauf](dialog-36.json.gz) streckt alle drei Phasen auf die dreifache
Dauer. Die Zwischenauswertung der ersten zwölf Durchgänge dieses
Laufs entspricht daher keinem abgeschlossenen Zwölf-Durchgänge-Modell.

| Durchgänge | Schritte | m | Übung /402 | Kombination /786 | Wortlaut /738 | JSON-Werte beide /48 |
|---:|---:|---:|---:|---:|---:|---:|
|12|2|0,65|205|426|34|1|
|12|2|0,85|180|367|55|0|
|12|3|0,65|181|392|178|0|
|12|3|0,85|174|328|64|0|
|36|3|0,65|234|505|80|0|

Bei zwölf Durchgängen und beiden Schrittzahlen verbessert der kleinere
Anfangswert die Übertragung auf neue Kombinationen. Beim neuen Wortlaut
hängt die Richtung vom Zeittakt ab. Mehr Training verbessert bei drei
Schritten und `m=0,65` insbesondere die Entscheidungen nach Änderungen
von 12/48 auf 43/48. Beim neuen Wortlaut sinkt die Zahl richtiger
Wortoperationen von 163 auf 59 von 288. So sinkt die Gesamtzahl
richtiger Antworten dort trotz besserer Ergebnisse auf dem ersten
Aufgabensatz. Bei 44 von 48 korrekten JSON-Strukturen gelingen nach
36 Durchgängen 6 Textfelder und 5 Zahlen, ohne gemeinsame Treffer.

Die beiden Ergänzungen benötigen zusammen 388,50 s bei höchstens
376.912 KiB RSS. Der längere Lauf benötigt 678,70 s bei 376.108 KiB.
GPU-Messwert in beiden Reihen maximal 298 MiB. Zur Nachprüfung wie
oben `dialog_results.py` und `dialog_fields.py` mit den jeweiligen
Archiven aufrufen. Alle Zahlen betreffen weiterhin nur den Seed 16452.
