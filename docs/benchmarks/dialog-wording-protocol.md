# Welche Hinweise helfen bei neuen Programmierfragen?

Das Ziel sind kurze, korrekte Python-Ausdrücke aus deutschsprachigen
Anweisungen. Der [bisherige Versuch](dialog-programs.md) scheiterte
an allen 256 Formulierungen außerhalb des Trainings. Längere Zahlen
brachten [weitere Fehler](dialog-width.md). Wir behalten die strenge
Auswertung mit Syntaxbaum bei. Ausgaben werden nie ausgeführt.

## Kontrollierter Vergleich vor dem Training

Das [neue Trainingsmaterial](tools/dialog_wording.py) enthält
8.064 Dialoge und exakt dieselben Zieltexte in derselben Reihenfolge
wie `width`. Ein Drittel der Fragen bleibt bestehen. Für die anderen
zwei Drittel erhält jede Operation sechs neue Formulierungen,
darunter Fragen, Aussagen und umgekehrt formulierte Vergleiche.

* `linked` verbindet jede Formulierung mit einem festen Hinweis zur
  Form und einer festen Satzreihenfolge.
* `crossed` rotiert die Hinweise über die sechs Formulierungen und
  variiert zusätzlich die Reihenfolge beider Sätze.

Beide Dateien enthalten dieselben Wörter, Satzzeichen und
737.632 UTF-8-Bytes. Der Wortschatz wird ausschließlich aus dem
Training bestimmt. Beide Graphen verwenden Startwert 16463, 160
innere Zellen, Grad 40, drei Schritte, 24 Epochen mit Batchgröße 32,
Lernrate 0,005, AdamW für den Zellversatz, die drei Trainingsphasen
und unveränderte direkte Tokenports. Einschließlich der Zielwerte
werden die Übergänge und die Zahl der gelisteten Ziele verglichen.
Nur der Unterschied zwischen den zwei neuen Läufen untersucht die
Kopplung von Wortlaut und Ausgabehinweis. Gegenüber `width` ändern
sich unter anderem auch Lernrate, Dauer und Startgraph.

## Auswertung

Primär bleiben die 256 unbekannten Formulierungen aus dem ersten
Vergleich. Ein Vorteil durch das Variieren des Hinweises erfordert
mindestens 26 zusätzliche Treffer sowie mindestens 230 von 256
Treffern je Gruppe mit neuer Kombination oder Satzreihenfolge.
Auch neue Namen und neue zweistellige Zahlen bleiben im Test. Wir
berichten die 160 gemeinsamen Fragen mit der lokalen Referenz, für
die bereits Entwicklungsergebnisse vorliegen. Zusätzlich werden
**256 weitere Formulierungen** vor dem neuen Lauf festgelegt.
Dort lautet die gleichbleibende Bitte am Schluss „Einen
Python-Ausdruck bitte.“ Die korrekten Ausdrücke selbst kommen weder
im neuen Training noch in den alten Trainingsdateien vor.

Die alten Graphen `varied` und `width` werden zu Vergleichszwecken
auch auf die zusätzlichen Fragen angewandt. Die neue Wortwahl ist
auf dieses enge Gebiet zugeschnitten. Ein Erfolg hier würde nur
einen Teil der Aufgaben eines Programmierassistenten abdecken.

~~~sh
tool=docs/benchmarks/tools/dialog_wording_runs.py
for variant in varied width
do
  python3 -B "$tool" "/tmp/$variant-new.json.gz" --label "$variant" \
    --checkpoint "$PROGRAMS/$variant"/12*.nvt
done
for variant in linked crossed
do
  python3 -B "$tool" "/tmp/$variant-new.json.gz" --device 0 \
    --train "/tmp/wording-$variant" --variant "$variant"
done
~~~
