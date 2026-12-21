# Integrierter Textpilot

Der Pilot trainiert die kontinuierliche zyklische Token-Architektur
auf bestehenden englischen Fachtexten. Er verwendet 3.072 Neuronen,
vier Schichten, Zielgrad 24 und zwei interne Schritte pro Zeichen.
Synapsen, Embedding und Vokabularprojektion einschließlich Bias
umfassen zusammen 146.014 Koeffizienten. Die Eingabe wird in eine
feste ASCII-Zeichenmenge normalisiert. Das Modell trainiert mit
Cross-Entropy, AdamW und Sequenz-BPTT auf der CPU.

```sh
cargo run --release --locked --features checkpoint --example train_text -- \
  ../NERVA/docs/spatial-tissue.md ../NERVA/docs/tissue-stability.md \
  ../NERVA/docs/development-field.md ./text-pilot-17 512
```

Der Ausgabepfad muss neu sein. Die drei Dateien dienen in dieser
Reihenfolge dem Training, der Validierung und dem Test. Sie stammen
aus Framework-Commit `1901867` und teilen ein Fachgebiet.
Der Pilot zieht mit festem Seed vier Sequenzen pro Update.
Validierung und Test verwenden je die ersten 16 getrennten
Fenster mit 24 Vorhersagen. Die Bigramm-Referenz verwendet
Add-One-Glättung und dieselben Testvorhersagen. Die Auswertung
nach 512 Updates ist ein einzelner Pilotlauf ohne Modellauswahl.
Die Laufzeit auf dem Ryzen 9 7900X lag bei 49,305 Sekunden.

| Messwert | Verlust in Nats pro Zeichen |
| --- | ---: |
| Validierung vor Training | 5,903842 |
| Validierung nach Training | 2,722474 |
| Test nach Training | 2,671691 |
| Bigramm auf dem Test | 2,555242 |

Der Lauf erzeugt `training.nt` und `model.nt`. Nach erneutem Laden
prüft er den identischen Testverlust und generiert zu zwei
Testprompts mit Temperatur 0,8. Beispiel für den Anfang einer
Ausgabe mit Prompt `local resour`:

> ivlllall and wo the ons on thepathe gerozeedes

Das Modell erzeugt Zeichenfolgen aus einem gespeicherten
Trainingslauf. Die Ausgabe ist noch kaum lesbar, und der
Testverlust liegt über der einfachen Bigramm-Referenz. Ein
Transformer-Vergleich, weitere Seeds und breitere Korpora
stehen aus.
