# Die Bestätigung an 84 weiteren Namen verfehlt beide Kriterien

Die [vorab festgelegte Prüfung](dialog-words-foils-protocol.md) umfasst
20 Starts (16748–16767), vier Trainingsbedingungen und im Haupttest
1.680 Namen je Bedingung. Die 84 zusätzlichen Namen und die zwölf
aus der Entwicklungsphase bilden gemeinsam die 96 möglichen Anfragen.
Für jeden zusätzlichen Namen werden mit Wolf und Rabe je alle 96
Anfragen gestellt. Zur vollständigen Lösung gehören beide passenden
Antworten und 190 korrekte Zurückweisungen. Eine einzelne falsche
Silbe im Namen kann die richtige Antwort ändern.

| Training | Beide passenden Antworten /1.680 | Alle 192 /1.680 | Frage ohne Hinweis /1.680 | Alle 193 /1.680 |
|---|---:|---:|---:|---:|
| Wortteile | 1.231 | 164 | 1.231 | 83 |
| Einzelzeichen | 1.006 | 0 | 1.422 | 0 |
| Wortteile mit Fragen ohne Hinweis | 1.442 | 65 | 1.634 | 65 |
| Wie zuvor mit Strukturentwicklung | 1.404 | 56 | 1.658 | 56 |

* **Primär** bringen Wortteile 164 zusätzliche vollständige Namen
  gegenüber Einzelzeichen, mit einem Vorteil in 12 Starts und acht
  Gleichständen. Gefordert waren 336 und 14. Kein Start erreicht in
  irgendeiner Bedingung 75 von 84 vollständigen Namen.
* **Sekundär** bringen die Fragen ohne Hinweis 403 zusätzliche Treffer
  in dieser Situation und einen Vorteil in 17 Starts. Der Verlust
  von 99 vollständigen Namen überschreitet die Grenze von 84. In
  diesen Aufgaben ist `?.` bei fehlendem Hinweis die vereinbarte
  Antwort. Die Eigenschaft des erfundenen Tiers bleibt unbestimmt.
* Strukturentwicklung gegenüber denselben Aufgaben ohne Wachstum
  ergibt in Summe neun vollständige Namen weniger und 24 richtige
  Antworten ohne Hinweis mehr. Dieser Vergleich ist explorativ.

## Welche Stelle macht Schwierigkeiten?

Die Zahlen zählen korrekte Zurückweisungen nach Austausch genau
einer Silbe oder nach einer Änderung an mehreren Stellen.

| Training | Erste /8.160 | Zweite /8.160 | Dritte /7.680 | Zwei /103.200 | Drei /192.000 |
|---|---:|---:|---:|---:|---:|
| Wortteile | 6.625 | 5.930 | 5.195 | 87.230 | 176.266 |
| Einzelzeichen | 5.391 | 5.193 | 4.356 | 78.558 | 163.299 |
| Mit Fragen ohne Hinweis | 6.901 | 5.009 | 3.834 | 83.425 | 175.510 |
| Mit Strukturentwicklung | 6.112 | 5.712 | 4.597 | 84.936 | 173.569 |

Eine nachträgliche Prüfung vergleicht alle Antwortprofile mit den acht
Möglichkeiten, feste Teilmengen der drei Silbenpositionen zu vergleichen.
Ein Beispiel für eine Abkürzung liefert Start 16749 mit Fragen ohne
Hinweis. Auf sämtlichen 18.432 Anfragen nach Definitionen aus allen
96 Namen entspricht das Verhalten exakt der Regel „Bei gleicher erster
Silbe antworte mit der genannten Eigenschaft, sonst `?.`“. So werden
`Zaluko`, `Zalufe` und `Zalura` gleichbehandelt. Nur eines der 80
Profile stimmt mit einer der acht einfachen Regeln vollständig überein.
Diese Diagnose vergleicht Antworten und hat keinen Zugang zum Training.
Eine mathematisch identische innere Berechnung ist damit nicht belegt.

## Ressourcen und Wiederholung

Pro Graph 4.416 Updates à 24 Beispiele und 211.968 Ziele.
Die Bedingungen mit Wortteilen benötigen 2.949.888 Übergänge bzw.
2.892.820 bis 2.892.870 mit gekürzten Fragen. Einzelzeichen erfordern
6.041.088 Übergänge. Jede Bedingung beginnt bei 168 Zellen und 3.852
Synapsen. In der Entwicklungsbedingung entstehen 32 Zellen,
64 Relaiskanten und 768 weitere Kontakte, 96 werden entfernt.
Die 80 Trainingsläufe belegen zusammen 25.167,94 CPU-s, die
Messungen an vier Ständen 2.082,12 CPU-s, das Einfrieren 2,30 CPU-s.
Der höchste gemeldete RSS eines Einzelprozesses liegt bei 340.752 KiB.

[Archiv mit den freien Antworten](dialog-words/foils.json.gz) ·
[Folgeversuch mit veränderter Reihenfolge](dialog-words-syllables.md)

~~~sh
p=docs/benchmarks/tools
f=docs/benchmarks/dialog-words/foils.json.gz
python3 -B "$p/dialog_word_foils.py" "$f"
python3 -B "$p/dialog_word_shortcuts.py" "$f"
cargo build --locked --release --example neural_dialog --features checkpoint
root=$(mktemp -d)
python3 -B "$p/dialog_word_foils.py" "$root/foils.json.gz" --train "$root/foils" \
  --binary target/release/examples/neural_dialog --jobs 6
~~~
