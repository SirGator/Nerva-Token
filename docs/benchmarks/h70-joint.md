# H70-F · Speichern, Behalten und Überschreiben gemeinsam lernen

**Die gemeinsame Anpassung von Schreibregel und Lesekopf verbessert
gezielte Änderungen nach 0 und 16 Fülltokens.** Das Hauptkriterium
erfüllen alle zehn bisherigen und neun von zehn neuen Graphen.
Bei 64 Fülltokens sinkt die Erfolgsquote auf unter zwei Prozent.
Ein auf längere Eingaben vorbereiteter Lesekopf hilft deutlich.
Mit dieser Vorbereitung schneidet ein konstant offenes Gatter
bei Länge 64 in beiden Gruppen besser ab.

[Vorabplan](h70-joint-protocol.md) · [Parametersuche](h70-joint-fit.tsv) ·
[720 Messzeilen](h70-joint.tsv) · [Rust-Versuch](../../examples/key_value_recall/edge_joint.rs) ·
[Auswertung](tools/h70_joint_report.py)

## Wie oft gelingt eine vollständige Änderung?

Das Netzwerk speichert vier Zuordnungen. Nach einer Ablenkung durch
einzelne Schlüssel soll es einen Wert austauschen. Aus demselben
Zustand werden beide möglichen neuen Werte unabhängig getestet.
Ein Treffer verlangt alle vier richtigen Antworten vor der Änderung
und alle vier richtigen Antworten nach **jeder** Alternative. Ein
einziger Fehler unter den zwölf Antworten genügt für einen Fehlschlag.

### Neue Graphen und Füllfolgen

Vollständige Treffer in Prozent, jeweils von 19.200 Fällen.

| Schreibregel und Lesekopf | Sofort | 16 Tokens | 64 Tokens |
|---|---:|---:|---:|
| Bisheriges Modell aus D | 9,26 | 0,73 | 0,09 |
| Nur Lesekopf neu trainiert | 9,43 | 2,07 | 0,26 |
| Nur Schreibregel ersetzt, alter Kopf eingefroren | 11,28 | 0,51 | 0,00 |
| **Beide gemeinsam angepasst** | **59,88** | **29,15** | **1,29** |
| Direkte Spurenmerkmale im Gatter entfernt, Kopf neu trainiert | 48,30 | 25,83 | 1,47 |
| Spur vor der Anfrage gelöscht | 0,00 | 0,00 | 0,00 |

Nach 16 Tokens gelingen mit gemeinsamer Anpassung 5.597 von 19.200
vollständigen Änderungen. Einzeln sind 68,16 % der angeforderten neuen
Werte und 89,88 % der unveränderten Antworten richtig. Vor der
Änderung werden 70,15 % der Belegungen vollständig abgerufen.
Diese Maße erfassen unterschiedliche Anforderungen.

### Vergleich mit den bisherigen Graphen

| Schreibregel und Lesekopf | Sofort | 16 Tokens | 64 Tokens |
|---|---:|---:|---:|
| Bisheriges Modell aus D | 10,70 | 0,92 | 0,04 |
| Nur Lesekopf neu trainiert | 10,51 | 2,38 | 0,16 |
| Nur Schreibregel ersetzt | 15,39 | 1,22 | 0,02 |
| **Beide gemeinsam angepasst** | **67,25** | **45,97** | **0,34** |
| Direkte Spurenmerkmale entfernt | 56,29 | 39,93 | 0,80 |
| Spur gelöscht | 0,00 | 0,00 | 0,00 |

Alle 60 Referenzzeilen stimmen in den Zählern mit [H70-E](h70-update.md)
überein. Vier Änderungsfälle teilen ein Präfix, bei Länge null sind
beide Füllfolgen identisch. Die Kriterien zählen Graphen als Replikate.
Neue Graphen und Füllfolgen variieren gleichzeitig. Ihre jeweiligen
Anteile am Unterschied zwischen den Gruppen sind damit offen.

### Vorab festgelegte Entscheidungen

Für jeden Graphen mussten beide Längen 0 und 16 die Anforderung erfüllen.
Je Gruppe waren mindestens acht von zehn Graphen erforderlich.

| Kriterium | Bisherige Graphen | Neue Graphen |
|---|---:|---:|
| Gemeinsame Anpassung mindestens 10 Prozentpunkte über D, höchstens 5 Punkte Verlust bei Vorabfrage und unveränderten Antworten | 10/10 | 9/10 |
| Gemeinsame Anpassung mindestens 5 Punkte über reinem Kopftraining | 10/10 | 9/10 |
| Reines Kopftraining mindestens 10 Punkte über D | 0/10 | 0/10 |

Bei Seed 1031 reichen 5,94 % nach 16 Tokens für die ersten beiden
Kriterien nicht aus. Der Vergleich mit reinem Kopftraining verwendet
die gleiche Trainingsvorschrift und jeweils einen zur Schreibregel
passenden Kopf. Die direkte Übernahme der neuen Regel mit eingefrorenem
D-Kopf zeigt, wie stark das Ergebnis von dieser Abstimmung abhängt.

## Was das Gatter gelernt hat

Die deterministische Suche mit 33 Bewertungen auf zwei separaten
Graphen senkte die Validierungs-NLL von 0,7551 auf 0,2962 Nats.
Für die vorzeichenbehaftete lokale Koaktivität e und die bisherige
Spur s wurde folgende Regel ausgewählt.

```text
z = s / (0,001 + |s|)
g = sigmoid(−0,5 + 12 |e| + 9 |z| + 8 e z)
```

Der Kopf wird für jeden Kandidaten auf Trainingsbelegungen neu angepasst.
Die Suche gewichtet den Abruf vor dem Wechsel, den neuen Wert und
die übrigen Antworten danach gleich. Die 15 ursprünglichen
Testbelegungen bleiben von Training und Validierung ausgeschlossen.
Geänderte Testbelegungen können mit zuvor gesehenen Belegungen
übereinstimmen. Diese Studie verwendet ein synthetisches Vokabular
und einen trainierten Lesekopf. Sie prüft keine Sprachqualität.

Für jede Evidenz gilt in reeller Arithmetik
`g ≥ sigmoid(−0,5 + 9 |z|)`. Sobald der Spurbetrag 0,001 erreicht,
liegt die Stärke bei mindestens 98,20 %. Diese
[Lean-Schranke](https://github.com/SirGator/NERVA_Math/blob/483f68e/Token/Memory/SynapticTrace.lean)
betrifft die Öffnung des Gatters. Der tatsächliche Schreibbeitrag
enthält zusätzlich den Faktor e. Wie oft die Schwelle im Lauf
überschritten wird, wurde hier nicht gemessen.

## Explorative Kontrollen

Der [Zusatzplan](h70-joint-controls-protocol.md) entstand nach dem
Hauptversuch. Die [480 Kontrollzeilen](h70-joint-controls.tsv) vergleichen
dieselbe Architektur bei konstanter Schreibstärke und nach Erweiterung
des Kopftrainings. Die Gatterparameter blieben fest.

| Regel | Längen im Kopftraining | Bisherige Graphen bei 0 / 16 / 64 | Neue Graphen bei 0 / 16 / 64 |
|---|---|---:|---:|
| Konstant 0,5 | 0 und 16 | 54,52 / 40,69 / 4,56 % | 46,01 / 26,38 / 3,40 % |
| Konstant 1 | 0 und 16 | 64,17 / 44,12 / 0,48 % | 54,47 / 29,26 / 2,04 % |
| Gelernt | 0 und 16 | 67,25 / 45,97 / 0,34 % | 59,88 / 29,15 / 1,29 % |
| Konstant 1 | 0, 16 und 64 | 58,14 / 45,16 / 27,96 % | 48,30 / 36,72 / 26,42 % |
| Gelernt | 0, 16 und 64 | 60,97 / 46,48 / 24,72 % | 54,77 / 37,39 / 23,48 % |

Der erweiterte Lesekopf nutzt dieselbe Gatterdynamik und 50 % mehr
Trainingszeilen. Bei Länge 64 verbessert sich damit die gelernte
Variante auf 19 von 20 Graphen. Beim sofortigen Wechsel sinkt die
Quote auf allen 20 Graphen. Mit erweitertem Kopf liegt die gelernte
Regel bei Länge 64 nur auf fünf Graphen über der offenen Kontrolle.
Diese Ergebnisse begrenzen die Aussage über die Notwendigkeit eines
selektiven Schreibgatters.

## Transfer bei widersprüchlichen Zuordnungen

Der [Transfertest](h70-joint-transfer.tsv) verwendet die bisherigen
Graphen und gemischten Füllfolgen aus [H70-D](h70-local.md). In D zählt
der ursprüngliche Wert, in F der letzte gültige. Bei 64 nachfolgenden
Fülltokens unterscheiden sich diese Werte in 13.760 von 19.200 Anfragen.
Dieselben Antworten wurden gegen beide Regeln ausgewertet.

| Regel | Ursprünglicher Wert richtig | Letzter gültiger Wert richtig | Bei Konflikt ursprünglich / zuletzt / anderer |
|---|---:|---:|---:|
| Bisheriges Modell aus D | 72,41 % | 35,05 % | 9.695 / 2.523 / 1.542 |
| Gemeinsame Anpassung aus F | 42,42 % | 61,83 % | 4.107 / 7.834 / 1.819 |

Stehen die 64 gemischten Tokens vor den vier Paaren, stimmen beide
Zielregeln überein. Hier steigt die Einzelquote von 38,24 % auf
46,39 %. Das Netz erhält keinen Hinweis darauf, welche Regel für
einen Strom gelten soll. Die unterschiedliche Präferenz hängt vom
Training ab. Eine flexible Umschaltung ist damit noch offen.

[H70-G](h70-read.md) untersucht mit der Schreibregel aus F und dem
erweiterten Kopftraining, wie sich eine lokale Leseregel auf Speicherung
und späteren Abruf auswirkt.

## Reproduktion

Token `a78f30c`, NERVA `1f69b1f`, NERVA_Math `483f68e`, CPU, Rust
1.101.0. Das Suchprotokoll und alle 1.440 Messzeilen aus Hauptversuch,
Transfer und Kontrollen wurden bytegleich reproduziert.
Die archivierten Koeffizienten sind das Ergebnis der ersten
Suche. Der Vergleich der Suchprotokolle prüft ihre Reproduktion vor
der Auswertung. Die folgenden Befehle laufen im Token-Repository.

```bash
set -e
cargo build --locked --release --example key_value_recall
bin=target/release/examples/key_value_recall
tools=docs/benchmarks/tools
out=$(mktemp -d)
mkdir -p "$out"/{update,transfer,controls}
python3 -B "$tools/h70_fit_local.py" --joint > "$out/fit.tsv"
cmp "$out/fit.tsv" docs/benchmarks/h70-joint-fit.tsv
for seed in 801 809 811 821 823 827 829 839 853 857 1009 1013 1019 1021 1031 1033 1039 1049 1051 1061
do
  if [ "$seed" -lt 1000 ]; then
    fillers=(911 919)
    "$bin" --h70-transfer "$seed" -0.5 12 9 8 > "$out/transfer/$seed.tsv"
  else
    fillers=(929 937)
  fi
  "$bin" --h70-joint "$seed" "${fillers[@]}" -0.5 12 9 8 > "$out/update/$seed.tsv"
  "$bin" --h70-constant "$seed" "${fillers[@]}" -0.5 12 9 8 > "$out/controls/$seed.tsv"
done
python3 -B "$tools/h70_joint_report.py" --combine "$out"/update/*.tsv > "$out/joint.tsv"
python3 -B "$tools/h70_joint_report.py" --controls --combine "$out"/controls/*.tsv > "$out/joint-controls.tsv"
python3 -B "$tools/h70_transfer_report.py" --combine "$out"/transfer/*.tsv > "$out/joint-transfer.tsv"
for table in joint joint-controls joint-transfer
do
  cmp "$out/$table.tsv" "docs/benchmarks/h70-$table.tsv"
done
python3 -B "$tools/h70_joint_report.py" "$out/joint.tsv"
python3 -B "$tools/h70_joint_report.py" --controls "$out/joint-controls.tsv"
python3 -B "$tools/h70_transfer_report.py" "$out/joint-transfer.tsv"
```
