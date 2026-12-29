# Verwechselt der Graph ein großes M mit einer Rechenanweisung?

Im [Schreibweisenvergleich](dialog-instructions.md) erschien bei
`Markdown` in 89 von 140 Aufgaben ein falscher Stern. Alle 112
einzeln auftretenden großen M im Training gehörten zu Multiplikationen.
Hier verändern wir diese Zuordnung bei gleichen Häufigkeiten.

## Versuchsplan

Grundlage sind die 8.064 Zeilen von [crossed](dialog-wording.md).
Je Rechenart erhalten 784 von 1.008 Aufgaben ein Zusatzzeichen in
eckigen Klammern. Eine feste Sortierung nach dem Hash der Beispielkennung
bestimmt die Zeilen. Die Markierung steht je zur Hälfte vor und hinter
dem Prompt. Nur der Buchstabe zwischen den Klammern ändert sich.
Alle Antworten bleiben unverändert. Im Test gibt es keine Markierungen.

| Zuordnung | zusätzliche M bei Multiplikation | je anderer Rechenart | übrige Markierungen |
|---|---:|---:|---:|
| tied | 784 | 0 | Q |
| balanced | 0 | 112 | Q |
| uniform | 98 | 98 | Q |

Damit stehen bei `balanced` einschließlich der ursprünglichen M
genau 112 einzelne M pro Rechenart. Q trägt komplementäre Information.
Das Experiment identifiziert die Wirkung der gemeinsamen Zuordnung.
Die synthetischen Markierungen ersetzen keinen Sprachkorpus.

Der Rust-Tokenizer muss in allen drei Fällen dieselben 514 Ports
einschließlich identischer Häufigkeit auf Eingabe- und Zielseite
erzeugen. Die Skripte prüfen diese Voraussetzung, die Positionen,
die Verteilung von M und Q und die Testaufgaben. Alle drei Läufe
verwenden dieselbe Entwicklung, Stabilisierung und Feinabstimmung
wie `crossed` mit Startwert 16463. Wir zählen 24 Epochen, 6.048
Updates, 8.230.656 Übergänge und 1.225.728 Zielentscheidungen.
Die Eingabe und Ausgabe bleiben direkt neuronal.

## Auswertung vor dem Training

Primär vergleichen wir die letzten Stände von `balanced` und `tied`
bei 160 expliziten Anweisungen mit `Markdown`. Für einen Nutzen
verlangen wir zusammen

- mindestens 40 weniger falsche Multiplikationen auf den 140 Aufgaben
  mit einer anderen Rechenart,
- höchstens drei verlorene richtige Operatoren bei den 20 Multiplikationen,
- mindestens acht zusätzlich vollständig richtige Ausdrücke von 160,
- mindestens 150 von 256 vollständigen Treffern bei neuen Kombinationen
  für `balanced`.

Wir berichten auch `uniform`, die Kleinschreibung `markdown`, die
kurze Anweisung, die übrigen Auswertungsgruppen und die Kontrollstände
nach 18 Epochen. Die ursprüngliche Fassung ohne Zusatzzeichen dient
als Orientierung. Ein einzelner Startwert und die bereits untersuchten
Aufgaben erlauben keine unabhängige Bestätigung allgemeiner Sprachqualität.

~~~sh
for variant in tied balanced uniform
do
  python3 -B docs/benchmarks/tools/dialog_label_runs.py "/tmp/$variant.json.gz" \
    --train "/tmp/train-$variant" --variant "$variant" --seed 16463 --device 0
done
~~~
