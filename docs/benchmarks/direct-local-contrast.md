# Das Tier wirkt noch, das Modalverb spricht stärker dagegen

Auf **allen 20 neuen Grundgraphen** 16272 bis 16291 fällt bei
vier trainierten Schritten der mittlere Einfluss des Tieres zwischen
Schritt drei und vier. Zugleich überwiegt auf Schritt vier ein
negativer Beitrag des ungeübten Modalverbs. Am selben Zeitpunkt
gewinnt das passende Tierverb bei 773 von 960 geübten und **0 von
320 ungeübten** Paaren. Damit ist das erste [Prüfkriterium](direct-local-contrast-protocol.md)
erfüllt.

## Was die Ausgabeneuronen zeigen

Ausgehend von Ruhe durchlaufen wir alle 8 × 4 möglichen Eingaben für
beide Verbzuordnungen. Wir messen 21 Logits ohne Zeitfortschritt.
Die Ausgabe jedes Verbs wird mit dem Mittel der sieben anderen Verben
verglichen. Der wirkliche Wettbewerb umfasst weiterhin alle 21 Ausgänge.
Für ein festes Verb ist D(r,c) dieser Abstand bei Tier r und Modalverb c.
Zu diesem Verb gehört Tier i. Mit dem im Training von i ausgesparten
Modalverb j gilt

    B = Mittel über alle Eingaben
    A = Mittel der Zeile i − B
    M = Mittel der Spalte j − B
    W = D(i,j) − B − A − M

B mittelt sich über alle acht Zielverben zu null. A und M sind
gemittelte Wirkungen des Austauschs der Eingaben bei sonst gleichem
Graphen. W ist der verbleibende Anteil der Kombination. Diese Zerlegung
lokalisiert keine einzelne Synapse. Die ersten zwei Schritte des
Modalverbs ändern hier noch keinen Ausgang abhängig von seiner Identität.

| Schritt des Modalverbs | Tier A | Modalverb M | Kombination W | Abstand | Richtige Verben geübt / 960 | Ungeübt / 320 |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 0,251 | 0 | 0 | 0,251 | 0 | 0 |
| 1 | 0,354 | 0 | 0 | 0,354 | 0 | 0 |
| 2 | 0,408 | 0 | 0 | 0,408 | 6 | 2 |
| 3 | 0,326 | −0,393 | −0,088 | −0,155 | 173 | 0 |
| **4** | **0,223** | **−0,868** | **−0,103** | **−0,748** | **773** | **0** |
| 5 | 0,124 | −1,146 | −0,066 | −1,088 | 510 | 0 |
| 6 | 0,060 | −1,276 | −0,034 | −1,249 | 291 | 0 |

Jedes Modalverb ist mit zwei bestimmten Tieren in den Lerndaten
nie kombiniert. Es liefert dadurch einen statistischen Hinweis gegen
die beiden zugehörigen Verben. Bei drei trainierten Schritten ist am
regulären Entscheidungspunkt A = 1,741 und M = −0,251. Dort gelingen
288 von 320 ungeübten Verben. Nur einen zusätzlichen Schritt im selben
Verlauf später bleiben 18. Dieser spätere Zeitpunkt ist diagnostisch.

## Stärkere Nachwirkung als Eingriff

Die beiden Faktoren multiplizieren die vorige Zellaktivität vor tanh.
Die Ausgabe bleibt bei 0,30. Diesmal zählen ganze Sätze wie im
[Dauerversuch](direct-local-duration.md), einschließlich Punkt.
Beide Wörterbücher werden mit dem Profil mix2/3/1/17/1/1/1 ausgebildet.

| Schritte | Eingang | Innen | Start Tier / 320 | Start Paar / 320 | Strom Tier / 10.240 | Strom Paar / 10.240 |
|---|---:|---:|---:|---:|---:|---:|
| 3 | 0,30 | 0,30 | 0 | 288 | 9.685 | 9.380 |
| 3 | 0,30 | 0,50 | 1 | 320 | 7.020 | 10.240 |
| 3 | 0,60 | 0,30 | 2 | 317 | 8.131 | 10.240 |
| 3 | 0,60 | 0,50 | 4 | 316 | 4.046 | 10.133 |
| 4 | 0,30 | 0,30 | 215 | 0 | 7.152 | 0 |
| 4 | 0,30 | 0,50 | 91 | 16 | 8.053 | 468 |
| 4 | 0,60 | 0,30 | 55 | 17 | 7.137 | 517 |
| 4 | 0,60 | 0,50 | 2 | 303 | 5.831 | 9.835 |

Die gemeinsame Erhöhung bei vier Schritten verbessert den vorgegebenen
Strom auf allen 20 Graphen. Zugleich kostet sie 213 freie Starts und
1.321 freie Fortsetzungen. Bereits nach dem Tierwort ist in 303 von
320 Fällen das richtige Tierverb der eindeutige Gewinner. Es kommt
ein Wort zu früh. Der Eingriff verfehlt damit das zweite Kriterium.
Kein Profil erreicht in allen vier Aufgaben 95 %.

## Wiederholung

[Messungen](direct-local-contrast) mit allen 71.680 Ausgabemustern,
Wortfolgen und Kontakten. Rust vergleicht die kontinuierliche Messung
direkt mit dem eingefrorenen Modell. Python prüft die Zeitpunkte und
die Übereinstimmung der Entscheidungen mit den freien und vorgegebenen
Einzelstarts. 320 Prozesse, 1.063,797 CPU-s, höchstens 23.180 KiB RSS
je Prozess. Für die Auswertung ist NumPy erforderlich.

~~~sh
cargo build --locked --release --example neural_signal --features checkpoint
python3 -B docs/benchmarks/tools/test_direct_local_contrast.py
python3 -B docs/benchmarks/tools/direct_local_contrast.py
python3 -B docs/benchmarks/tools/direct_local_contrast.py --collect /tmp/new-contrast --jobs 7
~~~
