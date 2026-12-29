# Welche Rolle spielt die Position eines Störtexts beim Lernen?

Wir übernehmen die beiden Trainingspläne mit Hintergrund aus dem
[ersten Versuch](dialog-background-protocol.md). Bei 960 der 6.130
Aufgaben wird der Zusatztext jetzt unmittelbar nach dem ersten Punkt
eingefügt. 288 betreffen die Zuordnung zwischen Namen und Nummer,
672 einen Wechsel zwischen Personen. Bei den restlichen Aufgaben
bleibt der Ausschnitt vor der Frage. Der [Versuchscode](tools/dialog_cutpoints.py)
erzeugt die Positionsdatei aus den Trainingsfragen.
Ihre SHA-256-Prüfsumme ist `60546f62b101dcf25cd518c3b1c64799bc4bd5b522b22d5a1035d6bfbd44c5a2`.

Alle Beispiele einschließlich der verschobenen bleiben in derselben
Reihenfolge. Der eigene Zufallsstrom für die Zusatztexte erhält
dieselben Parameter. Die vorhandenen 255.000 überwachten Tokens
und die 552.232 zusätzlichen Eingaben bleiben gleich. Es gibt keinen
neuen Trenner. Die eingefügten Ausschnitte enden weiterhin mit einem
Zeilenumbruch und können mitten in einem Wort beginnen. Die Positionen
sind reine Trainingsannotation. Beim Antworten liest das Netzwerk
alle Tokens der Frage über seine normalen Eingangsneuronen.

## Entscheidung

Wir bewerten nur den letzten Graphen je Einstellung. Das Entwicklungsziel
sind mindestens 8 von 16 vollständigen Nummernpaaren nach zwei
Zwischensätzen und mindestens 12 von 16 beim letzten Namen nach
demselben Abstand. Der erste Wert misst die Wirkung eines frühen
Hinweises. Der zweite schützt die Verwendung neuerer Angaben.
Zusätzlich berichten wir über frühere Namen, andere Abstände,
die kurzen Aufgaben und Kosten.

Der [bisherige Test mit Unterbrechungen](dialog-interruption.md) ist
bekannt. Er nutzt ganze Sätze und einen anderen Text als das Training.
Die verglichenen Modelle haben dieselbe Initialisierung 16452 und
die zwei bereits beschriebenen lokalen Schreibregeln. Eine neue
Verallgemeinerung über Graphen oder Texte würde weitere unabhängige
Prüfungen erfordern.

~~~sh
cargo build --release --locked --features cuda,checkpoint --example neural_dialog
"$GERMANQUAD/.venv/bin/python" -B docs/benchmarks/tools/dialog_cutpoints.py \
  /tmp/cutpoints.json.gz --train /tmp/cutpoints --data "$GERMANQUAD"
python3 -B docs/benchmarks/tools/dialog_cutpoints.py /tmp/cutpoints.json.gz
~~~
