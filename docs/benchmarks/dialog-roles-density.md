# Die späte Rollenwahl gelingt auf neuen Paaren

**470 von 480** Einzelentscheidungen und **110 von 120**
vollständigen Vierergruppen mit 16 Kernzellen. Jeder der 20
Startgraphen löst mindestens vier seiner sechs neuen Paare in
beiden Reihenfolgen mit beiden Auswahlreizen. Bei allen elf
Graphen, für die `FC` und `CF` zurückgehalten waren, stimmen
`FC1 → F` und `FC2 → C`. Diese Messungen betreffen sechs bekannte
Buchstaben und zwei bekannte Steuerzeichen. Sie belegen keinen
Transfer auf eine unbekannte Sprache oder auf neue Zeichen.

## Vorab festgelegter Vergleich

[Protokoll](dialog-roles-density-protocol.md) nach der
[Entwicklungsserie](dialog-roles-coverage.md), vor diesen Läufen.
Je 20 frische Graphen 16490 bis 16509 mit unabhängig umbenannten
Aufgaben. Die Vergleiche innerhalb eines Starts teilen alle
Trainingsbeispiele, Reihenfolgen und Prüffälle. In der gewählten
Bedingung B verbessern sich 17 von 20 gegenüber A, zwei bleiben
gleich, einer verschlechtert sich. Der Gesamtgewinn beträgt 45
vollständige Paare. Gefordert waren 14 Verbesserungen und 24
zusätzliche Paare. Das absolute Ziel von mindestens 16 erfolgreichen
Graphen wird ebenfalls erreicht.

| Modell | Kern / Grad | Kanten | bekannt /720 | neu /480 | beide /240 | alle vier /120 | ≥4 Paare /20 | erste erhalten /240 | CPU s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A Referenz | 32 / 12 | 400 | 720 | 412 | 173 | 65 | 8 | 239 | 46,77 |
| B gewählt | 16 / 12 | 304 | 720 | 470 | 230 | 110 | 20 | 240 | 33,03 |
| C gleicher Anteil wie B | 32 / 24 | 792 | 720 | 471 | 231 | 113 | 20 | 240 | 69,27 |
| D geringerer Grad | 16 / 8 | 200 | 720 | 425 | 185 | 76 | 13 | 239 | 26,65 |
| E Kantenbudget wie B | 42 / 8 | 304 | 716 | 308 | 79 | 21 | 1 | 215 | 45,01 |
| F früherer Gate-Start | 16 / 12 | 304 | 720 | 439 | 200 | 84 | 13 | 240 | 31,97 |
| G ohne Zell-Gate | 16 / 12 | 304 | 720 | 236 | 24 | 1 | 0 | 135 | 27,29 |
| H ohne schnelle Spur | 16 / 12 | 304 | 720 | 470 | 230 | 110 | 20 | 240 | 32,69 |
| I Entwicklung und Oja | 16 / 12 | 304 anfangs | 720 | 473 | 233 | 113 | 19 | 240 | 38,24 |

In B trifft jedes Eingabeneuron anfänglich zwölf von 16
Kernzellen. C erreicht den gleichen Anteil mit doppelter Breite.
E hat genau das Kantenbudget von B, aber jeder Rezeptor trifft
nur acht von 42 Zellen. Diese Beobachtung motiviert die Trennung
der Eingangs- und Ausgangsprojektion. Im Versuch ändern sich auch
Kernrekurrenz, Rückkopplung und Anfangsgewichte.

Der gemeinsame Zellzustand wird mit dem erlernten Anteil
`sigmoid(R × bisherige Aktivität + I × Eingang + b)` aktualisiert.
B beginnt bei −4, 8, −0,5 und F bei −1, 4, −0,5. G lernt
720/720 bekannte Antworten ohne diesen Faktor, auf unbekannten
Paaren gewinnt 171-mal sogar ein Ausgang außerhalb der beiden
Kandidaten. B produziert ausschließlich Kandidaten des Paars.
H zeigt, dass die Aufgabe auch ohne schnelle Schreibvorgänge
gelingt. Das schließt eine Bedeutung der Spuren bei anderen
Zeiträumen und Reizen nicht aus.

I startet mit exakt denselben Ausgangswerten wie B. Vier
Relaiszellen entstehen, dazu acht Relaiskanten, 53–59 neue
Verbindungen zwischen bestehenden Zellen und 11–12 entfernte.
Die 36 Zellen haben am Ende 354–360 Kanten. Die kleine Differenz
zu B trennt weder die Beiträge der Strukturänderungen noch die
Wirkung des lokalen Lernens.

## Was bleibt nach einer Pause?

Vollständig gelöste Paare von 120. Zwischen den Buchstaben und
der Zahl werden bei den letzten beiden Spalten echte Schritte
ohne Eingang ausgeführt. „Ohne Schreiben“ gilt ab Folgenbeginn.
Die Pausen gehörten bisher nicht zur Trainingsverteilung.

| Modell | normal | Spur gelöscht | Zellen gelöscht | beide gelöscht | ohne Schreiben | +6 | +24 |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 65 | 66 | 0 | 0 | 66 | 2 | 0 |
| B | 110 | 110 | 0 | 0 | 110 | 12 | 0 |
| C | 113 | 113 | 0 | 0 | 113 | 23 | 0 |
| D | 76 | 76 | 0 | 0 | 76 | 2 | 0 |
| E | 21 | 21 | 0 | 0 | 21 | 0 | 0 |
| F | 84 | 84 | 0 | 0 | 84 | 2 | 0 |
| G | 1 | 1 | 0 | 0 | 1 | 0 | 0 |
| H | 110 | 110 | 0 | 0 | 110 | 11 | 0 |
| I | 113 | 113 | 0 | 0 | 114 | 12 | 0 |

B fällt von 470 über 319 auf 104 richtige Einzelantworten.
Bei sechs zusätzlichen Schritten bleiben zwölf vollständig
gelöste Paare. Nach 24 bleibt keines übrig. Damit ist noch offen,
ob die Zellzustände nach dieser Zeit unzureichend trennen oder ob
die Ausgabe auf einen bestimmten Zeitpunkt abgestimmt ist.

## Prüfpfad

180 Läufe mit jeweils 2.040 Updates, 24.480 Zielen und 288.000
physischen Schritten. Zusammen 350,92 CPU-Sekunden bei bis zu
101.780 KiB RSS je Prozess. Die zusätzliche Generierung aus allen
720 Exporten traf in 77.760 Fällen ein Maximum der Messung.
Aufwand 4,29 CPU-Sekunden und bis zu 103.892 KiB. Gleichstände
sind in allen Erfolgszahlen Fehler. Das [Archiv](dialog-roles/density.json.gz)
enthält für alle Prüfungen die vollständigen Logits.

~~~sh
python3 -B docs/benchmarks/tools/dialog_role_density.py docs/benchmarks/dialog-roles/density.json.gz
cargo build --locked --release --example neural_dialog --features checkpoint
python3 -B docs/benchmarks/tools/dialog_role_density.py neu.json.gz --train neue-graphen \
  --binary target/release/examples/neural_dialog
~~~

Im [Folgeversuch](dialog-roles-silence.md) lernen dieselben Zellen
mit Pausen zwischen dem zweiten Zeichen und der Auswahl.
