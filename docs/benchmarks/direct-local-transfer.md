# Neue Kombinationen und die Identität hemmender Quellen

**117 von 160 neuen Anfängen** liefern das richtige Verb und anschließend
einen Punkt in beiden separat trainierten Wörterbüchern. Damit fehlen
elf Treffer zum [festgelegten Ziel](direct-local-transfer-protocol.md).
Ersetzen wir die Quellen aller neu gebildeten hemmenden Kontakte
durch andere hemmende Zellen, sinkt der Mittelwert auf **99 von 160**.
Der Vorteil gegenüber diesem Tausch erfüllt das eigene Kriterium.

## Versuchsaufbau

„Hunde können“, „Hunde sollen“, „Hunde wollen“, „Hunde dürfen“ sind vier
mögliche Anfänge. Auf jedem Graphen lernt jedes der acht Tiere mit
drei Modalverben. Das vierte erscheint im Training nur bei anderen
Tieren. Alle Zahlen beruhen auf 20 neuen Graphen. Jeder Graph lernt
dieselbe Aufgabe zweimal aus identischen Starts mit unterschiedlichen
Verbzuordnungen. Die Tiernamen und Verben bleiben aus dem
[vorigen Experiment](direct-local-offset.md) erhalten. Pro Netz
18.432 Übergänge aus 256 Durchgängen mit je 24 kurzen Sätzen. Die
Eingabe endet nach dem Modalverb. Die Wahl des Verbs aus allen 21
Ausgängen wird direkt zurückgegeben und muss den Punkt auslösen.

| Eingriff | Bekannte Paare / 480 | Neue Paare / 160 | Neu einzeln / 320 | Verb allein / 320 | Verbverlust neu in Nats |
|---|---:|---:|---:|---:|---:|
| Lokal gelernt | 409 | 117 | 271 | 283 | 2,527 |
| Zufällige Quellwahl beim Lernen | 66 | 13 | 69 | 75 | 2,907 |
| Neue E gesperrt | 0 | 0 | 0 | 0 | 3,175 |
| Neue I gesperrt | 269 | 64 | 203 | 217 | 2,591 |
| Grundstrom nach Training entfernt | 373 | 92 | 240 | 258 | 2,375 |
| Keine neuen Kurzzeitspuren | 409 | 117 | 271 | 283 | 2,527 |
| I vertauscht, Lauf 1 | 348 | 96 | 241 | 257 | 2,584 |
| I vertauscht, Lauf 2 | 353 | 99 | 246 | 259 | 2,581 |
| I vertauscht, Lauf 3 | 368 | 100 | 253 | 267 | 2,582 |
| I vertauscht, Lauf 4 | 352 | 101 | 252 | 267 | 2,584 |

Jede Permutation vertauscht nur Quellidentitäten an den neuen
hemmenden Verbindungen. Empfänger, Gewicht und Polarität jedes
Kontakts bleiben gleich. Die 42 hemmenden inneren Zellen werden
zyklisch permutiert. Die Gesamtheit aller neuen Ziele derselben
Quelle zieht gemeinsam um. Die vier Permutationen sind Kontrollläufe
auf denselben Graphen. Der Vergleich zählt 20 unabhängige Graphstarts,
davon 17 mit einem Vorteil gegenüber dem Mittel der Vertauschungen.
Die 18 zusätzlichen Paare überschreiten die geforderte Differenz
von 16. Die Aktivitätsverteilung der gewählten Quellen kann sich beim
Tausch ändern. Ein spezifisches Muster wechselseitiger Hemmung zwischen
Wörtern ist damit noch nicht gezeigt.

## Fehlerbild

Von den 37 falschen ersten Wahlen bei neuen Anfängen entfallen 24 auf
ein weiteres Modalverb und sechs auf einen vorzeitigen Punkt. Betrachtet
man nachträglich nur die acht Verben, wäre in 309 von 320 Fällen das
richtige am stärksten. Diese Diagnose beschränkt den zulässigen
Wortschatz künstlich. Die reguläre Ausgabe bleibt offen für alle Wörter.
In zwölf weiteren Fällen erscheint nach dem richtigen Verb kein Punkt.
Auch hier erhöht der gelernte Grundstrom die Trefferzahl bei schlechterem
Verbverlust. Gewinnen und hohe Wahrscheinlichkeit sind verschiedene Ziele.

Die Zuordnung ist unabhängig vom Modalverb. Eine einfache gespeicherte
Tier-Verb-Tabelle könnte diese Aufgabe lösen. Das Experiment zeigt
begrenzten Transfer auf neue Paare. Es prüft keine beliebige Verwendung
grammatischer Rollen und kein Sprachverständnis.

## Prüfung und Kosten

Die [Rohdaten](direct-local-transfer) enthalten alle Verbwerte,
die freie Folgeentscheidung und die Permutationszyklen. Das Prüfskript
rekonstruiert die Trennung von Übung und Test sowie die Treffer auf
beiden Zuordnungen. 40 Prozesse verbrauchten zusammen 193,20
CPU-Sekunden bei maximal 19.756 KiB RSS je Prozess.

~~~sh
python3 -B docs/benchmarks/tools/direct_local_transfer.py
cargo test --release --locked --example neural_signal --features checkpoint local_pairing
cargo build --release --locked --example neural_signal --features checkpoint
python3 -B docs/benchmarks/tools/direct_local_transfer.py --collect /tmp/new-local-transfer
~~~
