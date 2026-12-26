# H87 · Freie Fortsetzung mit größeren Fast-Netzen

Mit 1.000 Neuronen erzeugt Fast bei zehn Initialisierungen **1.440 von
1.440 Folgen vollständig richtig**. Jede Folge besteht aus sieben frei
erzeugten Tokens nach 64 Zwischentokens. Das jeweilige Tier-Jahreszeit-Paar
fehlt im Training des Lesekopfs. Die Aufgabe hat nur sechs mögliche
Zielfolgen. Schon bei 1.000 Neuronen kann die Trefferquote daher weitere
Verbesserungen in diesem Test nicht mehr anzeigen.

[Versuchsplan](h87-quality-protocol.md) · [Pilotdaten](h87-quality.tsv) ·
[Zusatzkontrollen](h87-quality-controls.tsv) · [Auswerter](tools/h87_quality.py)

## Pilot mit den vorab ausgewählten Seeds 12201–12203

| Neuronen | Ausgänge | Tierverb | Jahreszeitverb | Exakte Folgen | Quote |
|---:|---:|---:|---:|---:|---:|
| 256 | 256 | 97,92 % | 99,54 % | 421/432 | 97,45 % |
| 1.000 | 1.000 | 100 % | 100 % | 432/432 | 100 % |
| 10.000 | 10.000 | 100 % | 100 % | 432/432 | 100 % |

Je Seed kommen 24 Geschichten mit je sechs Kombinationen zum Einsatz.
Beide größeren Netze gewinnen gegenüber 256 Neuronen je nach Seed
1,39, 0,00 und 6,25 Prozentpunkte. Der Mittelwert beträgt 2,55 Punkte.

## Explorative Kontrollen nach dem Pilotlauf

**Feste Auslesebreite.** Bei 256 vorab gleichmäßig über die vier Schichten
verteilten Merkmalen erreichen 1.000 und 10.000 Neuronen mit denselben drei
Seeds ebenfalls je 432/432. Dieser Befund zeigt, dass für den Erfolg
256 Ausgänge genügen. Die Eingabebreite wächst von 65 auf 251 und 2.501.
Die gesamte Eingabeenergie, die Embeddings und die Vernetzung ändern sich
mit. Der Beitrag der rekurrenten Dynamik allein bleibt offen.

**Weitere Seeds.** Mit voller Auslese erreicht das 1.000er-Netz auch bei
den sieben weiteren H86-Initialisierungen alle 1.008 Treffer. Über alle
zehn Seeds liegt die [H86-Referenz](h86.tsv) bei 1.259/1.440 (87,43 %).
Die Differenz von 12,57 Prozentpunkten hängt stark von Seed 12205 ab.
Er allein liefert 116 der 181 zusätzlichen Treffer. Neun Seeds gewinnen,
einer bleibt gleich und fünf gewinnen mindestens fünf Prozentpunkte.
Die Fälle pro Seed teilen sich Netz und Trainingsmaterial.

Die Qualitätsmessung endet bei 10.000 Neuronen. Für die optionale Stufe
mit 50.000 hätte bereits die Erfassung der Trainingsaktivitäten das
Zeitbudget überschritten. Die [Ressourcenmessung](h87-resources.md)
reicht bis zu einer Million Neuronen und enthält keinen solchen Transfervergleich.

## Nachvollziehen

Die Auswertung prüft mit Python ohne Zusatzpakete die Vollständigkeit
und alle 432 bei 256 Neuronen neu generierten Folgen gegen H86. Alle
stimmen überein.

```sh
python3 -B docs/benchmarks/tools/h87_quality.py docs/benchmarks/h87-quality.tsv \
  --controls docs/benchmarks/h87-quality-controls.tsv
```

Für die Neuberechnung exportiert Rust nur die Trainingsantworten.
Der gewichtete Ridge-Fit verwendet bei 10.000 Ausgängen die duale
Darstellung mit 3.395 Zeilen. Beim ersten ausgelassenen Paar jedes
256er-Seeds unterschieden sich die gewichteten Trainingsscores zwischen
primalem und dualem Fit um weniger als acht Billionstel mal zehn
($8\\times10^{-11}$. Die freie Generierung mit Rückführung läuft in Rust.

```sh
cargo build --locked --release --example context_generation
out=$(mktemp -d)
uv run --no-project --python 3.14 --with numpy==2.5.5 --with scipy==1.18.1 \
  python -B docs/benchmarks/tools/h87_quality.py "$out/pilot.tsv" \
  --controls "$out/controls.tsv" --reproduce --jobs 3
cmp "$out/pilot.tsv" docs/benchmarks/h87-quality.tsv
cmp "$out/controls.tsv" docs/benchmarks/h87-quality-controls.tsv
```
