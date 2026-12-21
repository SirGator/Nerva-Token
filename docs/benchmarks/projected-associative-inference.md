# Assoziative Inferenz mit komprimierten Schlüsseln

```sh
cargo run --locked --release --features cuda --example memory_copy -- --projected-associative-cuda
```

Der Token-Readout kann benachbarte Feature-Koordinaten mit
`BlockMean` zu einem Schlüssel zusammenfassen. Der Vektor für
die Abfrage nutzt dieselbe Projektion. Die Blockmittelwerte
werden vor dem Schreiben und Lesen L2-normalisiert. Value und
Vokabularprojektion verwenden weiterhin die volle Breite.
Bei Value-Breite d und Blockbreite b speichert die Matrix
d × ⌈d/b⌉ Skalare. Unvollständige letzte Blöcke verwenden
ihre tatsächliche Breite.

Das Profil verwendet Delta-Schreibregel, Retention 0,90 und
Mischgewicht 0,35. Pro Größe und Seed starten die drei
Blockbreiten mit demselben initialisierten Backbone. Es findet
kein Training statt. Die 512- und 1.024-Neuronen-Modelle haben vier
Schichten, Verbindungsgrad vier und vier interne Schritte pro
Token. Gemessen wird eine aktive Sequenz auf dem Ryzen 9 7900X
und mit CUDA-Backbone auf der RTX 3060. Der Kontextspeicher bleibt
auf der CPU.

Nach einem Aufwärmdurchlauf misst jedes Backend drei Wiederholungen
über zwölf Validierungssequenzen mit Verzögerung 64. Das ergibt
2.592 gemessene Token pro Seed und Variante. Die Messung umfasst
den gesamten Forward-Pfad einschließlich Transfers. Ein separater
Durchlauf vergleicht alle Logits zwischen CPU- und CUDA-Backbone
bei gleicher Blockbreite. Die Tabelle zeigt Durchsatzmediane
über fünf Seeds. Die [Rohdaten](projected-associative-inference.csv)
enthalten auch p50 und p95.

| Neuronen | Blockbreite | Key-Breite | Kontextskalare | CPU Token/s | CUDA Token/s |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 1 | 128 | 16.384 | 9.643 | 6.955 |
| 512 | 4 | 32 | 4.096 | 14.619 | 9.164 |
| 512 | 16 | 8 | 1.024 | 16.377 | 9.878 |
| 1024 | 1 | 256 | 65.536 | 3.305 | 2.802 |
| 1024 | 4 | 64 | 16.384 | 6.210 | 4.644 |
| 1024 | 16 | 16 | 4.096 | 7.871 | 5.494 |

Bei beiden Größen steigt der gemessene Durchsatz mit größerer
Blockbreite auf beiden Backends. Die maximale absolute
Logit-Abweichung zwischen CPU- und CUDA-Backbone bei identischer
Blockbreite beträgt 1,192 × 10⁻⁶.
Blockmittelwerte können unterschiedliche Feature-Muster auf
denselben Schlüssel abbilden. Das Profil vergleicht Laufzeit
und Backend-Parität je Projektion. Die Wirkung der Projektion
auf trainierte Modellqualität bleibt offen.
