# H97 · Optimierung des nativen Kopfes bei festem Zustand

Wir verwenden H95 mit Seeds 13501–13503, 1.000 Zellen, vier Ticks,
Grad 16 und allen 256/64/64 Geschichten für Training, Validierung und
Test. Für jede Initialisierung bleiben Graph und Einbettungen unverändert.
Fast schreibt mit Faktor 0,65. NoWrite setzt ihn auf null. Die Eingaben
des Kopfes sind die 250 bereits zentrierten und skalierten Werte aus
`TokenStep.features`. Alle Ausgaben konkurrieren im selben 135er-Wortschatz.

Drei Zielfunktionen teilen sich denselben Zustand. All zählt alle 22
Ziele gleich. W32 gewichtet das Tierverb an Position 19 mit Faktor 32.
Verb ignoriert die übrigen Positionen beim Fit. Bei jedem Durchlauf gilt
die mittlere gewichtete Kreuzentropie mit L2-Strafe auf den nativen
Gewichten einschließlich Bias. Wir wählen $λ=10^{-8}$ vor der Auswertung
nach Sichtung der Streuung der Trainingsmerkmale. Die Optimierung beginnt
bei null und verwendet bis zu 300 L-BFGS-Schritte. Die Validierung
steuert weder Dauer noch Auswahl. Die Messung untersucht die Lösbarkeit
am festen Graphen bei abweichendem Rechenbudget von H95.

Mit Zeilen $X$ einschließlich Eins für den Bias und normierten
Trainingsgewichten $D$ berechnen wir
$LL^T=0{,}02 X^T D X + λI$. L-BFGS arbeitet in Koordinaten $B$ mit
$W=L^{-T} B$. Die Logits sind $X L^{-T} B$ und die Strafe ist
$λ ‖L^{-T} B‖_F^2 / 2$. Die Umrechnung nach $W$ erfolgt vor der
Testauswertung. Der Rust-Kopf rechnet die Logits in FP32.

Primär zählen wir Paare mit zwei korrekten Verben unter allen 135 Tokens.
Zusätzlich messen wir den ungewichteten Gesamtverlust, den Verbverlust,
Einzeltreffer, Wechsel des vorhergesagten Tokens und die wechselseitige
Bevorzugung des jeweiligen Zielverbs vor dem Verb der Gegenprobe. Die
richtigen vorherigen Wörter werden wie in H95 vorgegeben.

## Ergänzende Kontrolle

Nach den ersten Messwerten von All ergänzen wir Raw. Raw optimiert
dieselbe Zielfunktion wie All mit demselben L-BFGS-Verfahren bis zum
gleichen Iterationslimit direkt in den ursprünglichen Koordinaten.
Die Zahl der Auswertungen pro Iteration kann variieren. Die Kontrolle
prüft die Bedeutung der Koordinatenwahl für diesen begrenzten Fit.
