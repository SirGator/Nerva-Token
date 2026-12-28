# Wo geht der Unterschied zwischen Weiß und Schwarz verloren?

In den [Farbversuchen](direct-local-switch.md) werden 24 von 160
Antworten richtig. Wir wiederholen die gleichen 40 Lernläufe und
beobachten auf separaten Kopien die 246 inneren Zellen in dem Moment,
in dem sie den letzten Tick der Anweisung beeinflussen. Alle
abschließenden Farbwerte der 160 Fälle stimmen exakt mit dem
ursprünglichen Archiv überein.

## Einzelzellen und Kontaktwahl

Für jede Zelle betrachten wir die vier Präsynapsenaktivitäten nach
beiden Hinweisen. Die gemischte Komponente ist ein Viertel der
Differenz zwischen der Summe auf der Diagonalen und der Summe auf
der Gegendiagonalen. Zusätzlich prüfen wir, ob sich die beiden
Gruppen durch eine einzige Schwelle trennen lassen. Der Abstand
ist das Minimum der oberen Gruppe minus das Maximum der unteren
Gruppe in der besseren der beiden Richtungen. Nur positive Werte
erlauben eine strikte Trennung.

| Durchgänge | Stärkste absolute Komponente | Bester Abstand | Gemeinsame Quellen | Identische Quellmengen / 40 | Identische Beträge und Grundstrom / 40 |
|---:|---:|---:|---:|---:|---:|
| 0 | 0,000077 | −0,000026 | 0 | 40 | 40 |
| 16 | 0,000087 | −0,000029 | 4 | 40 | 0 |
| 64 | 0,000087 | −0,000034 | 16 | 29 | 0 |
| 256 | 0,000088 | −0,000024 | 16 | 29 | 7 |

Die ersten drei Messspalten sind Mediane über die beiden Zuordnungen
auf 20 Starts. Vor der ersten Bildung sind beide Quellmengen leer.
Zu keinem der vier Zeitpunkte gibt es auf irgendeinem Graphen eine
einzelne trennende innere Zelle. Zusammen könnten mehrere Zellen
dennoch ausreichen. Schon am Anfang ist die gemeinsame Komponente
klein und messbar. Die lokalen Bewertungen der möglichen Quellen für
beide Farbausgänge können sich unterscheiden. Berechnet man sie
diagnostisch für alle 246 Kandidaten, liegt dieselbe Quelle bei
allen 40 Läufen zu allen vier Messzeitpunkten auf dem ersten Platz.
Ein tatsächlicher neuer Kontakt ist nur bei freiem Platz und noch
fehlender Verbindung möglich.

Nach dem Lernen sind die Beträge und Grundströme beider Farbzellen
in sieben Läufen bis auf die gespeicherten Gleitkommawerte gleich.
In weiteren Läufen bleiben Unterschiede der Ausgänge sehr klein.
Diese nachträgliche Diagnose zeigt weder die Unmöglichkeit einer
passenden Kombination noch die Notwendigkeit einer neuen Zellfunktion.
Die Stärke der Übertragung, die zeitliche Mischung und die lokale
Auswahl sind getrennt zu prüfen.

[Quellaktivitäten, Bewertungen und Gewichte](direct-local-carriers).
Ein Wert −1 in den beiden Gewichtsspalten kennzeichnet einen fehlenden
Kontakt. 40 Prozesse, insgesamt 22,79 CPU-Sekunden und höchstens
21.660 KiB RSS je Prozess.

~~~sh
cargo build --release --locked --example neural_signal --features checkpoint
python3 -B docs/benchmarks/tools/direct_local_carriers.py
python3 -B docs/benchmarks/tools/direct_local_carriers.py --collect /tmp/new-local-carriers
~~~
