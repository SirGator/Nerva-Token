# Der Mittelwert bei der Bildung neuer Tokenkontakte

Die [gemeinsame Kontaktregel](https://github.com/SirGator/NERVA/blob/bffdffb/src/development/local_pairing.rs)
verbessert auf 20 neuen Graphen die kleinste Trefferquote von 40,31 %
auf 44,06 %. Das liegt unter dem [Ziel](direct-local-level-protocol.md)
von zehn Prozentpunkten Zuwachs. Der Mittelwert der vier Aufgaben
steigt bei 14 Grundgraphen. Keine Bedingung erreicht 95 % je Aufgabe.

Beim Wettbewerb fehlender Kontakte lernt der Empfänger aus der
Aktivität x der Quelle und der Differenz r zwischen gekoppelter
und freier Antwort. Die Punktzahl für eine Quelle mit Vorzeichen p ist

    p (Cov(x,r) + a Mittel(x) Mittel(r)) / √(Var(x) + a Mittel(x)² + ε).

Die [Rechnung in Lean](https://github.com/SirGator/NERVA_Math/blob/97b15fd/docs/recruitment-level.md)
zeigt die Verbindung zu einem lokalen Modell mit begrenzt anpassbarem
Grundstrom. Nach der Wahl bleiben die Regeln für Gewichte und
Grundströme unverändert. In einem Kontrolltest erzeugen identische
Quellen trotz unterschiedlichem a dieselben Gewichte und Grundströme.

## Ergebnisse auf 16318 bis 16337

Die sechs Entwicklungsgraphen 16312 bis 16317 bevorzugen a = 1/32
bei gleichmäßiger Verstärkung und roher Quellaktivität. Die
Einstellung löst 29 von 96 Einzelstarts ab Tier gegenüber 26 bei
a = 0. Die unabhängige Prüfung verwendet ungeübte Wortpaare und
beide Verbzuordnungen. Die innere Verstärkung im steilen Profil
beträgt 1 für Erregung und 17 für Hemmung. Jeder Graph wächst auf
336 eingehende Kontakte an den Ausgängen.

| Profil | a | Start Tier / 320 | Start Paar / 320 | Strom Tier / 10.240 | Strom Paar / 10.240 | Neu I / 13.440 |
|---|---:|---:|---:|---:|---:|---:|
| Gleichmäßig | 0 | 129 | 258 | 8.478 | 10.182 | 3.019 |
| Gleichmäßig | 1/32 | 141 | 279 | 8.369 | 10.179 | 2.974 |
| Steil | 0 | 0 | 292 | 10.018 | 9.505 | 1.301 |
| Steil | 1/32 | 0 | 292 | 10.021 | 9.469 | 1.211 |

In beiden getrennten Strömen zusammen gelingen im gewählten Modell
18.548 von 20.480 Fortsetzungen, mit Zufallsquellen bei gleicher
Polarität und gleichem Zeitpunkt null. Sperren der neu entstandenen
E lässt 90 übrig, Sperren der I noch 1.292. Gegenüber vier
Vertauschungen hemmender Quellen beträgt der Vorteil im Mittel
8.500,25 Sätze mit positiven Unterschieden auf allen 20 Graphen.
Ohne neue schnelle Spuren im Einsatz gelingen 37 Sätze mehr.

## Reproduktion

[Archiv](direct-local-level) mit dem Nenner von a im Profilnamen,
0 für vollständige Zentrierung. Entwicklung 216 Prozesse mit 652,000
CPU-s und maximal 20.336 KiB RSS, Prüfung 160 Prozesse mit 705,305
CPU-s und maximal 22.148 KiB RSS je Prozess.

~~~sh
cargo build --locked --release --example neural_signal --features checkpoint
python3 -B docs/benchmarks/tools/direct_local_level.py
python3 -B docs/benchmarks/tools/direct_local_level.py --collect /tmp/new-level --jobs 7
~~~
