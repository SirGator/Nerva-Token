# H96 · Lernt ein kleiner Transformer dieselbe Tierregel?

**Ja.** Bei identischer Trainingsfolge schafft der kausale Transformer
alle 96 Testpaare. Der native Fast-Kopf schafft kein vollständiges Paar.
Das gilt für die 1.000er-Fast-Referenz aus H95 mit gleichen Gewichten
für alle Ziele. Ein Paar verlangt zwei richtige Antworten auf zwei
Präfixe, die sich nur beim Tier unterscheiden. Acht Tokens liegen
zwischen Tier und Verb.

[Vorab festgelegter Vergleich](h96-reference-protocol.md) ·
[Ausführbarer Versuch](../../examples/context_reference.rs) ·
[Transformer-Daten](h96-reference.tsv) ·
[Fast-Daten](h95-weighted.tsv) · [Fast-Paare](h95-pairs.tsv)

## Gleiches Datenbudget

Die Netze beginnen mit zufälligen Gewichten. Je Seed sehen beide
dieselben 256 [Geschichten](h94-corpus.md) in derselben Reihenfolge.
16 Durchgänge mit je 5.632 Zielen ergeben 90.112 Trainingsziele.
Jeder Test enthält 64 andere Geschichten mit 1.408 Zielen. Die Tabelle
bündelt drei Initialisierungen (13501–13503) auf denselben Testtexten.
Die nächste Vorhersage erfolgt bei korrektem Präfix über alle 135 Tokens.

| Modell und Stand | Testverlust in Nats je Ziel | Verben richtig | Paare vollständig | Antwort wechselt |
|---|---:|---:|---:|---:|
| Fast, 1.024 Updates | 0,71979 | 24/192 | 0/96 | 0/96 |
| Transformer, 1.024 Updates | 0,84571 | 192/192 | 96/96 | 96/96 |
| Transformer, 256 Updates, explorativ | 0,61211 | 192/192 | 96/96 | 96/96 |

**Das Tierverb macht nur eines von 22 Zielen aus.** Der niedrigere
Gesamtverlust von Fast am festen Endpunkt geht mit schlechterer Nutzung
des Tiers im nativen Kopf einher. [Die separate Auslese in H95](h95.md)
zeigt, dass sich das Tier aus den Fast-Zuständen rekonstruieren lässt.
Hier bewerten wir die direkt trainierten Köpfe.

**Ergänzende Auswahl nach Validierungsverlust.** Beim Transformer war
die mittlere Validierungs-NLL nach 256 Updates bereits 0,63900 und
stieg bis zum Ende auf 0,80511. Nach Sichtung dieser Kurve wurde der
Lauf wiederholt und je Seed der Stand mit dem kleinsten
Validierungsverlust unter 0, 256, 512, 768 und 1.024 Updates ausgewertet.
Bei Gleichstand zählt der frühere Stand. Alle drei Transformer wählten
256, alle drei Fast-Läufe 1.024. Der gewählte Transformer hatte 22.528
Ziele gesehen. Für die Auswahl wurden dennoch je Lauf sämtliche 90.112
Trainingsziele verarbeitet. Der zusätzliche Test auf denselben
Geschichten ist explorativ. Ein frühester erfolgreicher Lernzeitpunkt
wurde nicht bestimmt.

## Parameter, Arbeit und Zustand

- **Trainierbare Werte.** Der [Transformer](../../examples/compare/transformer.rs)
  hat 82.951 Parameter. Die Projektionen für Einbettung und Ausgabe,
  Q/K/V und Attention-Ausgabe sowie SwiGLU plus Ausgabebias ergeben
  $2\cdot 135\cdot 64+4\cdot 64^2+3\cdot 64\cdot 256+135$. Beim [Fast-Modell](../../src/model.rs)
  ergeben 251 Eingänge, 250 Auslesewerte, 16.000 Kantengewichte und
  die zwei geteilten Zellparameter 83.772 Werte, also
  $135\cdot (251+250+1)+16000+2$. Graphstruktur und feste Skalierungen
  sind separat. Optimierer, Lernraten und Berechnungen unterscheiden sich.
- **Arbeit.** Die Medianzeit der 1.024 Trainingsaufrufe je Lauf
  (Summe pro Seed, dann Median) war 4,96 s für den Transformer und
  148,21 s für Fast aus dem H95-Archiv. Es sind CPU-Wandzeiten für
  diese Rust-Pfade. Die Läufe fanden zu verschiedenen Zeiten und unter
  unterschiedlicher Systemlast statt. Aufbau, Validierung und Test liegen
  außerhalb. Fast durchläuft vier Ticks mit je 16.000 möglichen
  Kantenbeiträgen pro Token. Die dichten Transformer-Projektionen
  benötigen rechnerisch 74.176 Multiplikationen pro Token zuzüglich
  Attention und weiterer Operationen. Die Zählweisen sind verschieden.
  Die Zeiten liefern keinen hardwareunabhängigen Rechenfaktor.
- **Zustand je Folge.** Bei Fast belegt allein eine gefüllte FP32-Spur
  mit 16.000 Werten 64.000 Bytes. Zellzustände und die
  [Strompuffer](../../src/model/event_stream.rs) kommen hinzu. Der
  lokale Transformer hält beim Greedy-Aufruf die Präfix-IDs und berechnet
  Schlüssel und Werte erneut. Ein hypothetischer persistenter FP32-Cache
  für diesen einen Block bräuchte $2\cdot 64\cdot 4=512$ Bytes pro Token,
  bei 22 Positionen also 11.264 Bytes. Das ist eine Speicherrechnung.
  Sie misst weder die Prozessspitze noch eine fertige Cache-Implementierung.

## Arbeitsreferenz für einen späteren Qwen-Vergleich

Für das Ziel „Qwen 27B“ wählen wir als konkrete Referenz die
[offizielle Veröffentlichung Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B)
mit [Revision 3756181](https://huggingface.co/Qwen/Qwen3.8-27B/tree/37561816e66b5b9153b1b64c10968c18c1e6f4a0).
Das vor- und nachtrainierte Modell kombiniert in 64 Sprachschichten
48 Gated-DeltaNet- mit 16 vollständigen Attention-Schichten.
Die [Konfiguration](https://huggingface.co/Qwen/Qwen3.8-27B/blob/37561816e66b5b9153b1b64c10968c18c1e6f4a0/config.json)
gibt vier KV-Köpfe à 256 Werte an. Bei zwei Bytes pro Wert ergäbe
allein der dichte KV-Anteil $16\cdot 2\cdot 4\cdot 256\cdot 2=65536$ Bytes je Token
und Folge, also 256 MiB bei 4.096 Tokens. Hinzu kommen DeltaNet-
und Faltungszustände, Verwaltungsdaten und Arbeitsbereiche.

Bei H96 selbst wurde Qwen nicht ausgeführt. Eine spätere
[separate Prüfung der quantisierten Fassung](assistant-reference.md)
misst deutsche Assistentenaufgaben. Für H96 waren eine
RTX 3060 mit 12 GiB Gerätespeicher und ältere Token-Checkpoints
verfügbar. Für 27 Milliarden Werte mit zwei Bytes pro Wert wären
bereits rund 54 GB für die Gewichte anzusetzen. Die 27B-Gewichte
wurden nicht geladen. Der kleine Transformer dient als kontrollierter
Vergleich innerhalb von H95. Seine Ergebnisse erlauben keine
Hochrechnung auf Qwen.

## Messplan für unterschiedliche Wortschätze

1. **Rohtext.** Im lokalen Bestand unter `Messungen/token-text/gutenberg-prose`
   liegen `pg55.txt`, `pg16.txt` und ältere Zeichen- und BPE-Modelle
   als `model.nt`. Die [Buchauswertung](tools/h70_local_books.py) und
   [Ladepfade](../../examples/train_text.rs) sind vorhanden. Diese
   Checkpoints verwenden andere Trainingspfade als H95. Der aktuelle
   135-Wort-Kopf deckt freie Prosa nicht ab. Als technischen Test für
   bytegenau rückübersetzbare Modelle pro Buch die ersten sieben vollständigen
   Abschnitte mit je 2.048 Unicode-Zeichen nach UTF-8-Dekodierung und
   Vereinheitlichung auf LF nutzen. Den ersten Abschnitt je Buch zur
   Prüfung des Formats zurückhalten. Das erste Zeichen jedes
   übrigen Abschnitts als Präfix getrennt kodieren, den Rest ebenfalls
   getrennt kodieren und den exakten Rückweg der Verkettung prüfen.
   Ohne Chat-Schablone, BOS- oder EOS-Wertung jede Fortsetzung mit
   richtigem Präfix bewerten. Summe der negativen Logwahrscheinlichkeiten
   durch $\ln(2)$ und die Anzahl gewerteter UTF-8-Bytes teilen.
   Bei gleichem Tokenizer zusätzlich Nats je Token berichten.
   Bekannte Bücher können in Vortrainingsdaten enthalten sein.
   Die lokalen Dateien enthalten je 16.000 Zeichen. Die SHA-256-Werte
   vor der Vereinheitlichung sind
   `c4365caa9bfa609838b19ae09199a6ea89b5a94e7cc5bd3a5a4fedda79e657a3`
   für PG55 und
   `484e36b634d9346cbe96f1cc92d5743f75c765b55ecac95030cb38ad77019b1a`
   für PG16.
2. **Neue Textpaare.** Vor dem Lauf feste Originalaufgaben auf Deutsch
   und Englisch samt IDs einfrieren. Je Sprache 32 Paare pro Distanz
   (16, 64, 256 durch Leerraum getrennte Zwischenwörter) mit vertauschten
   Hinweisen und eindeutigem Antwortwort. Den gleichen reinen Text
   vorgeben, Greedy bis zur ersten Wortgrenze nach der Antwort,
   höchstens 32 neue Tokens. Nach Entfernung äußerer Leerzeichen und
   Unicode-NFC zählen exakte Wörter und vollständige Paare je Sprache.
   Leere, unvollständige und überlange Antworten als Fehler zählen.
   Chat mit deaktiviertem Denken separat kennzeichnen. Ergebnisse
   gelernter Regeln und unbekannter Zuordnungen getrennt ausweisen.
3. **Ressourcen.** Je Lauf Modellrevision, Präzision, Backend, Hardware,
   Auslagerung und Tokenizer festhalten. Bei Batch eins und denselben
   Rohtexten getrennt Vorverarbeitung, Zeit zum ersten Token, freie
   Ausgabe in UTF-8-Bytes pro Sekunde, nutzbaren Zustand nach dem Präfix
   und Spitzen von RAM und VRAM erfassen. Nach einem Aufwärmlauf fünf
   synchronisierte Wiederholungen mit Median und Spannweite messen.
   Doppelte Speicheransichten nur einmal zählen. Gewichte, Optimierer,
   Kontextzustand, temporären Speicher und Replay getrennt ausweisen.
   Die Trainingsbilanz umfasst eindeutige Texte, tatsächlich verarbeitete
   Ziele samt Wiederholungen und Aufwand für Modellauswahl. Unbekannte
   Vortrainingsmengen und Rechenkosten von Qwen bleiben offen. Ein
   Vergleich eingefrorener Modelle bestimmt keine Trainingseffizienz.

## Reproduktion des gemessenen Vergleichs

```bash
cargo test --release --locked --example context_reference
cargo run --release --locked --example context_reference > target/h96-reference.tsv
diff -u <(cut -f1-10 docs/benchmarks/h96-reference.tsv) <(cut -f1-10 target/h96-reference.tsv)
```

Die letzte TSV-Spalte enthält die kumulierte Trainingszeit bis zum
jeweiligen Stand. Alle übrigen Felder stimmen beim Wiederholungslauf
überein. Für Fast gelten die [Reproduktionsschritte aus H95](h95.md).
