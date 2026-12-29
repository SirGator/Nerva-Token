# Welche Verzögerung verträgt der zweite Zellzustand?

Nach einer kurzen Frage trifft die beste Variante **173 von 220** neuen
Jahreszahlen. Die Kontrolle trifft 164. Der Gewinn von neun verfehlt
die [vorab festgelegten elf](dialog-year-slow-protocol.md). Bei
verlängerter Eingabe sinkt die Zahl von 25 auf 16. Die zweite getestete
Initialisierung liefert nur 13 Treffer nach einer Frage. Sie fällt
bereits bei den Trainingsbeispielen ab.

## Vergleich der vollständigen Antworten

Die Spalten bezeichnen die Kopplung am Anfang des Trainings. Alle
Läufe verwenden denselben Startgraphen 16461 und dieselben 3.520
Trainingsfragen. Pro Zeile gibt es 220 neue Jahreszahlen. In Klammern
stehen korrekte Antworten auf 220 nahe, im Training enthaltene Zahlen
in den vier bekannten Satzformen. Der Stopp gehört zur Aufgabe.

| Rahmen | Ohne zweiten Zustand | Anfangs positiv | Anfangs negativ |
|---|---:|---:|---:|
| `end` |206 (212)|116 (108)|213 (216)|
| `period` |193 (210)|146 (147)|207 (220)|
| `sentence` |175 (186)|17 (18)|173 (212)|
| `question` |164 (186)|13 (14)|173 (197)|
| `new` |66|11|53|
| `long` |25|12|16|

Im langen Rahmen erreichen die Kontrolle und beide Varianten 211,
220 und 211 formal gültige Jahreszahlen. Der Einbruch betrifft vor allem
den Inhalt. Beim negativen Start ist der Zugewinn bei `question` vor
allem bei der zweiten bis vierten Stelle sichtbar. Die erste stimmt
bei 219 statt 220 Antworten. Der Export der Kontrolle stimmt mit
[dem früheren gemischten Lauf](dialog-year-order.md) bytegenau
überein. SHA-256 `6c93961c016a533fcf3b3e4816d2799a494f3625fe558a42915161ba83b52647`.

## Wie sich die langsame Zelle verändert

Die Beiträge der vergangenen Ströme hängen von `ρ` und dem **Produkt**
aus Eingangsverstärkung `β` und Kopplung `κ` ab. Bei positiver
Startkopplung ist die Verstärkung bereits beim ersten Messpunkt
negativ. Beide Endstände haben ein negatives Produkt.

| Epoche | Positiver Start, ρ / β / κ | Negativer Start, ρ / β / κ |
|---|---|---|
|0|0,950 / +0,050 / +0,750|0,950 / +0,050 / −0,750|
|3|0,727 / −0,022 / +0,465|0,931 / +0,299 / −0,425|
|12|0,854 / −0,206 / +0,257|0,841 / +0,206 / −0,251|
|24|0,876 / −0,112 / +0,119|0,838 / +0,200 / −0,226|
|45|0,957 / −0,186 / +0,189|0,868 / +0,202 / −0,226|
|48|0,914 / −0,167 / +0,171|0,869 / +0,201 / −0,225|

## Zusatzprüfung am eingefrorenen Modell

Der protokollierte Verlust mittelt die Vorhersagen **vor** jedem
der letzten 330 Updates. Wir berechnen nachträglich den Verlust
an den 17.600 Zielpositionen der 3.520 Trainingsfragen auf der CPU
erneut. Bei jeder Position geben wir alle vorherigen richtigen
Zeichen vor. Die Spalte „alle fünf“ zählt die Fälle, in denen
sämtliche vier Ziffern und das Ende jeweils den höchsten Rang haben.
Bei allen drei Modellen stimmt das auf den 880 gemeinsamen Fragen mit
der freien Generierung auf der GPU überein.

| Lauf | Letztes Verlustfenster | Verlust am Endstand | Richtige Positionen | Alle fünf |
|---|---:|---:|---:|---:|
| [Ohne](dialog-year-copy/final/control.json.gz) |0,06724|0,06066|17265|3205|
| [Positiv](dialog-year-copy/final/positive.json.gz) |0,04099|0,58509|13959|1114|
| [Negativ](dialog-year-copy/final/negative.json.gz) |0,03669|0,03295|17456|3380|

Das letzte Verlustfenster enthält jede Trainingsfrage dreimal.
Die große Abweichung beim positiven Start motiviert eine
[Untersuchung einzelner Updates](../neural-dialog.md#die-letzten-lernschritte-einzeln-prüfen).
Die Endwerte allein lokalisieren die Änderung nicht. Alle Zahlen
stammen aus einer synthetischen Aufgabe mit eindeutiger Jahreszahl
und einem einzigen Startgraphen.

## Daten und Ressourcen

Pro Lauf 5.280 Updates, 3.886.080 Übergänge, 844.800 Zielentscheidungen
und zum Schluss 800 Zellen und 29.770 Verbindungen. Wandzeit in
Sekunden, Prozess-RSS in KiB. GPU-Speicher in MiB wird beim Training
alle 0,5 Sekunden abgetastet. Andere Prozesse liefen gleichzeitig.

| Archiv | Training s / RSS | GPU MiB | Freie Ausgabe s / RSS | Zusatzprüfung s / RSS |
|---|---|---:|---|---|
| [Ohne](dialog-year-copy/slow-control-16461.json.gz) |297,73 / 318948|298|3,89 / 285940|39,94 / 35284|
| [Positiv](dialog-year-copy/slow-positive-16461.json.gz) |344,40 / 318136|362|4,22 / 285096|56,18 / 31768|
| [Negativ](dialog-year-copy/slow-negative-16461.json.gz) |356,34 / 320736|362|4,15 / 284524|59,21 / 31700|

~~~sh
tools=docs/benchmarks/tools
d=docs/benchmarks/dialog-year-copy
for v in control positive negative
do
  src="$d/slow-$v-16461.json.gz"
  python3 -B "$tools/dialog_year_copy.py" "$src"
  python3 -B "$tools/dialog_year_final.py" "$src" "$d/final/$v.json.gz"
done
~~~

Die [Eingriffe in den eingefrorenen Graph](dialog-year-intervention.md)
prüfen den Anteil der drei gemeinsam trainierten Parameter am Einbruch.
