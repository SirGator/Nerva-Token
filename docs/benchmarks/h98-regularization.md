# H98 · Regularisierung vor dem ersten gemeinsamen Update

**Eine stärkere L2-Strafe beim Fit des Kopfes verkleinert den ersten
Verlustsprung in allen drei Initialisierungen.** Bei $λ=10^{-6}$ steigt
der Validierungsverlust im Mittel um 0,131 Nats pro Ziel. Beim ursprünglichen
$λ=10^{-8}$ waren es 2,732. Dafür beantwortet der stärker regulierte Kopf
vor dem Schritt 26 von 96 Paaren vollständig richtig, der ursprüngliche 35.

[Messwerte je Seed](h98-regularization.tsv) ·
[Versuchsaufbau des Warmstarts](h98-protocol.md) ·
[Rechenweg des Kopfes](h97-head-protocol.md) ·
[Programm](tools/h98_regularization.py)

## Vergleich auf der Validierung

Diese explorative Kontrolle entstand nach Sichtung des ersten Updates
von All. Wir ändern nur die L2-Stärke beim vorkonditionierten Fit.
Für jeden der Seeds 13501–13503 stammen die 5.632 Zeilen aus denselben
256 Trainingsgeschichten am festen Fast-Netz mit 1.000 Zellen.
Alle 22 Ziele je Geschichte erhalten gleiches Gewicht. Die Strafe
umfasst die nativen Gewichte und den Bias. Alle Fits erreichen die
Grenze von 300 L-BFGS-Schritten. Der erste gemeinsame Trainingsschritt
verwendet denselben gepaarten Viererbatch und die Standardlernraten.

Die Tabelle zeigt über drei Seeds gemittelte Verluste in Nats pro Ziel
auf je 64 Validierungsgeschichten. Die Treffer zählen über den ganzen
Wortschatz von 135 Tokens und beziehen sich auf den Startzustand. Die
mittlere Spalte der drei Verluste kombiniert den ursprünglichen Kopf mit
den Merkmalen, die das Netz nach dem gemeinsamen Update erzeugt.

| L2-Stärke | Verben / 192 | Paare / 96 | Vorher | Neue Merkmale, alter Kopf | Beide aktualisiert | Anstieg |
|---:|---:|---:|---:|---:|---:|---:|
| 10⁻⁸ | 113 | 35 | 1,362 | 4,041 | 4,093 | +2,732 |
| 10⁻⁷ | 112 | 37 | 1,347 | 2,092 | 2,135 | +0,788 |
| 10⁻⁶ | 94 | 26 | 1,147 | 1,250 | 1,278 | +0,131 |
| 10⁻⁵ | 64 | 15 | 0,985 | 0,996 | 1,011 | +0,026 |

## Was die Größenänderung des Kopfes erklärt

| L2-Stärke | Frobeniusnorm des Kopfes | RMS der Merkmalsänderung | Trainingsverlust beim Fit |
|---:|---:|---:|---:|
| 10⁻⁸ | 2.891,07 | 0,004400 | 0,330 |
| 10⁻⁷ | 980,50 | 0,004367 | 0,408 |
| 10⁻⁶ | 274,17 | 0,004316 | 0,501 |
| 10⁻⁵ | 75,09 | 0,004392 | 0,573 |

Die Norm umfasst die 135 × 250 gespeicherten FP32-Gewichte ohne Bias.
Die TSV rundet die Norm auf neun Nachkommastellen, weil sich beim
Aufsummieren der Quadrate die letzten FP64-Stellen ändern können.
Der Trainingsverlust lässt den Strafterm weg. Die RMS-Werte messen
die Änderung der zentrierten Kopfmerkmale über alle Validierungsziele
und Koordinaten. Alle drei Spalten sind Mittelwerte der drei Seeds.

Bei festem Kopf $W$ verschieben sich die Logits um $WΔx$. Die Schranke
$‖WΔx‖_2 ≤ ‖W‖_F ‖Δx‖_2$ wird bei kleinerer Gewichtsnorm enger. Hier
bleibt die mittlere Größe der Merkmalsänderung ähnlich, während der
Verlust mit altem Kopf und neuen Merkmalen deutlich weniger steigt.
Die Richtungen der Merkmalsänderungen und der Gewichte können sich
zugleich unterscheiden. Der Vergleich isoliert die Norm als Ursache
daher nur eingeschränkt.

Für diese Diagnose wurden keine Testwerte berechnet. Der längere
[Trainingslauf mit $λ=10^{-6}$](h98.md#stärkere-regularisierung) wertet
die Testgeschichten vor und nach 960 gemeinsamen Updates aus.

## Reproduktion

```bash
cargo build --locked --release --example fit_native --example fast_warmstart
out=$(mktemp -d)
uv run --no-project --python 3.14 --with numpy==2.5.5 --with scipy==1.18.1 \
  python -B docs/benchmarks/tools/h98_regularization.py "$out" --jobs 3
diff -u docs/benchmarks/h98-regularization.tsv "$out/regularization.tsv"
```

Mit `--penalty 1e-6` entsteht nur diese Stufe. Die vier Ordner heißen
`penalty-1e-8` bis `penalty-1e-5`. Der erneute Fit mit $λ=10^{-8}$
ergab alle drei ursprünglichen Kopfdateien bytegleich. Die Ergebnisse
des ersten Updates stimmen mit dem [Hauptlauf](h98-first-update.tsv)
überein. Für jede Stufe prüft das Skript zusätzlich den Anfangsverlust
nach dem Einlesen des Kopfes gegen seine native Projektion auf den
gespeicherten Merkmalen. Andere Rechenbibliotheken können die
Optimierungsverläufe ändern.
