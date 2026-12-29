# Prüfplan für wechselnde Vorgeschichten beim Lernen

Im [Entwicklungsversuch](dialog-writes.md) störte ein früherer
deutscher Text die folgende Antwort selbst bei ungesättigten Spuren.
Wir prüfen am selben Startgraphen 16452, ob ein Training mit
abwechslungsreicheren Ausschnitten diesen Effekt verringert.

| Lauf | Schreibregel während Training und Betrieb | Zusätzlicher Vorspann im Training |
|---|---|---|
| plain | Bisherig | Keiner |
| local | Lokal hemmend | Keiner |
| history | Bisherig | 0 bis 32 Tokens |
| combined | Lokal hemmend | 0 bis 32 Tokens |

Alle vier verwenden das [Rezept mit Zellregel](dialog-gate-protocol.md)
einschließlich der drei Entwicklungsphasen. Die lokale Hemmung
verwendet `--writes 0.65 -0.5 12 -6 -12`. Das Hilfsmaterial stammt
aus [GermanQuAD](german-reading-protocol.md), ausschließlich aus
den Absätzen der offiziellen Trainingsmenge. Wir fassen den Leerraum
jeweils zusammen und entnehmen 512 unterschiedliche Absätze von
300 bis 1.800 UTF-8-Bytes, sortiert nach SHA-256 von
`NERVA-background-1/` und dem normalisierten Absatz.
Die [Auswahl](tools/dialog_background.py) prüft
`a0db9902f2def23d8875356cf8f9f2e3a0b4ed1822f8b6718acf2e13c8d30255`.
Weder Fragen noch Antwortmarkierungen aus GermanQuAD gehen ins
Training ein.

Je acht Updates in zufälliger Reihenfolge viermal ohne Zusatztext,
je einmal 4, 8, 16 und 32 Tokens einschließlich eines Zeilenumbruchs.
Die Position im Absatz wird je Beispiel neu gezogen. Die Ausschnitte
dürfen mitten im Wort beginnen oder enden. Neue Tokenverbindungen
für die Kodierung sind ausgeschlossen. Alle vier Läufe nutzen die
gleiche Reihenfolge der 6.130 Aufgaben und dieselben 255.000 überwachten
Übergänge in zwölf Epochen. Die zusätzlichen Tokens kosten mehr
Rechenzeit. Wir prüfen die Übergangszahlen je Kontrast.

## Entscheidung

Primärer Entwicklungswert ist die **Zahl vollständig richtiger
Antworten nach 1.024 Tokens Fließtext** im
[bisherigen Versuch](dialog-history.md). Die neue Kombination soll
mindestens 80 von 160 erreichen und aus Ruhe mindestens 117 der 160
Aufgaben lösen. Für einen Vorteil der lokalen Hemmung gegenüber reinem
Training mit Vorspann verlangen wir mindestens 16 zusätzliche richtige
Antworten auf den langen Fließtext. Sekundär zählen Wiederholung,
weitere Längen, sämtliche neuen Kombinationen, veränderter Wortlaut
und Ressourcen. Pro Einstellung wird nur der letzte Graph bewertet.

Die Fragen und die zwei Störtexte sind bereits bekannt. Ein positiver
Ausgang würde eine Wiederholung mit anderen Graphen und unabhängigen
Texten rechtfertigen. Er wäre keine Aussage über das Erschließen
einer relevanten Information aus dem Vorspann.

~~~sh
cargo build --release --locked --features cuda,checkpoint --example neural_dialog
"$GERMANQUAD/.venv/bin/python" -B docs/benchmarks/tools/dialog_background.py \
  /tmp/background.json.gz --train /tmp/background --data "$GERMANQUAD"
python3 -B docs/benchmarks/tools/dialog_background.py /tmp/background.json.gz
~~~

`GERMANQUAD` bezeichnet das im [Leseprotokoll](german-reading-protocol.md)
erstellte lokale Datenverzeichnis. Für die reine Auswertung reichen
Python und das Ergebnisarchiv.
