# H83 · Soll die Richtung einer unerwarteten Bewegung die Plastizität erhöhen?

**Versuchsplan vor der Leistungsmessung.** Der [Detektor aus H82](h82.md)
reagiert auf Beträge. Bei identischen Beträgen bleibt seine Entscheidung
auch dann gleich, wenn eine Quelle überraschend die Richtung wechselt.
Wir prüfen, ob eine gelernte, lokale Richtungsprognose die Korrektur
einer Zuordnung erleichtert und die zweite Zuordnung schützt.
[H70-N](h70-prediction.md) hatte eine andere Prognose pro Zielneuron
an Tokengrenzen untersucht.

## Übergang nach einem internen Schritt

Jede Quelle merkt sich die vorige signierte Änderung $x$, ein Kreuzprodukt
$C$ und die Energie $V$, alle zunächst null. Die Vorhersage für die neue
Änderung hängt nur von der Vergangenheit ab.

$$p=x\,\operatorname{clip}_{[-1,1]}\left(\frac{C}{V+10^{-10}}\right),
\quad d=h(t)-h(t-1).$$

Wir vergleichen die Abweichung zur Prognose und zur gleich starken
Gegenprognose. So ändert eine Umkehr des Vorzeichens von $p$
weder die tatsächliche Bewegung noch den Betrag der Erwartung.

$$c=\frac{|d-p|-|d+p|}{|d|+|p|+10^{-5}},\qquad q=0{,}75+0{,}25c.$$

Erst anschließend lernt die Quelle für den nächsten Schritt mit
$C'=0{,}9375C+xd$, $V'=0{,}9375V+x^2$, $x'=d$.
Die Zeitskala ist vorgegeben. Die Statistik wird auf jedem internen
Schritt aktualisiert, auch in Eingabepausen. Sie dient ausschließlich
der Plastizität. Der Lesekopf sieht nur neuronale Ausgänge.

Die Zeitregel Fast aus H82 behält $\rho=0{,}5$, Schwelle $10^{-5}$
und Freigabe bei Abfall auf höchstens die Hälfte des Spitzenwerts.
An jedem qualifizierenden Maximum merken wir uns $q$. Erst bei der
nächsten Freigabe wirkt der zuletzt gemerkte Faktor auf den lokalen
Schreibbeitrag aller ausgehenden Kanten dieser Quelle. Die synaptische
Regel, die Referenzaktivität, Retention 1 und offenes Lesen bleiben
erhalten. Es gibt keine Information über Tokenrollen oder Zeitpläne.
Der Faktor kann den Beitrag relativ zur neutralen Modulation verstärken
oder abschwächen. Er ändert weder die Detektorschwelle noch das Vorzeichen
des Beitrags. Zukünftige Zeitpunkte können über Rückkopplung abweichen.

| Arm | Freigabe | Faktor vor Begrenzung |
|---|---|---|
| End | Feste Phase 4 | 1 |
| Fast | Lokale Zeitregel | 1 |
| Predict | Lokale Zeitregel | $q$ |
| Mirror | Lokale Zeitregel | $0{,}75-0{,}25c$ |

Der Schätzer lernt in beiden Richtungsarmen aus dem tatsächlichen Verlauf.
Mirror ändert nur die Verwendung der Prognose. Der Mittelwert beider
Faktoren auf demselben Verlauf ist konstant 0,75. Ein konstanter Faktor
lässt sich in die globale Skala einrechnen. Die Skala jedes Arms wird wie
in H82 auf getrennten Belegungen bei regelmäßiger Eingabe ohne Zielwerte
kalibriert, End mit 0,5 als Referenz. Wir messen die Summe tatsächlicher
absoluter Spuränderungen nach Begrenzung einschließlich der Abfrage.

## Gedächtnis und Auslese

Zehn neue Graphen (11401–11410), 128 Neuronen, 2.048 Kanten, vier
Schritte pro Rechteckreiz, keine Zusatzhemmung. Wir übernehmen die
[Aufteilung aus H82](h82-protocol.md). Pro Graph und Arm trainieren
wir den [pro Belegung ausgeglichenen linearen Kopf](h82-readout-protocol.md)
auf 2.592 Antworten. Ein zweiter Vergleich wertet dieselben Testaktivitäten
mit dem unveränderten Fast-Kopf desselben Graphen aus. Damit prüfen wir,
ob Änderungen des Abrufs vom erneuten Training der Auslese abhängen.
Kein gemeinsames Training der Graphgewichte.

Wir fragen die ersten beiden Zuordnungen vor und nach einer Korrektur der
ersten ab. Ein vollständiger Treffer verlangt alle vier richtigen Antworten.
Je Graph und Arm testen wir 120 Fälle pro Kombination aus gemischten oder
periodischen Symbolen und regelmäßigen oder wechselnden Abständen der
64 Ablenkungen. Bei wechselnden Abständen verwenden wir die 3/5-Paare
aus H82 mit 120 gesonderten Zeitfolgen pro Symbolart. Für Belegung
$i=0,\ldots,14$, erste Position $k=0,\ldots,3$ und Folge $j=0,1$
gilt der Seed $11600+8i+2k+j$, in beiden Symbolarten gleich.
Beide Zeitpläne liefern die gleiche Fläche in 256 Schritten.

Korrektur vor der Messung. Der Test auf getrennte Zeitfolgen hat eine
Überschneidung des ursprünglich geplanten Bereichs ab 11500 mit dem
Trainingsbereich 11300–11515 erkannt. Die 120 Testfolgen ab 11600
werden auf Eindeutigkeit und gegen alle 216 möglichen Trainingsfolgen
geprüft. Versuchsarme und Entscheidungskriterien bleiben gleich.

**Entscheidung.** Predict muss mit dem je Arm trainierten Kopf in allen
vier Umgebungen gegenüber Fast und Mirror jeweils mindestens zwei
Prozentpunkte mehr vollständige Treffer erreichen. Beide ursprünglichen
Antworten zusammen, die Korrektur und die durchgehend richtige zweite
Antwort dürfen jeweils höchstens einen Punkt verlieren. Die tatsächliche
Schreibmenge muss jeweils innerhalb von ±10 % der Kontrolle liegen. Alle
Vorgaben müssen auf mindestens acht der zehn Graphen gemeinsam gelten.
End und der feste Fast-Kopf dienen der Einordnung.

## Eingriff auf derselben Trajektorie

Zusätzlich messen wir den Vorschlag beider Richtungen bei **unveränderter
Fast-Dynamik**. Von den vier ursprünglichen Zuordnungen tauschen wir die
ersten beiden Werte, sofern sie verschieden sind. Danach präsentieren
wir in beiden Verläufen genau denselben ersten Schlüssel und seinen
ursprünglichen Wert. Einmal bestätigt das Paar den Zustand, einmal
korrigiert es ihn. Wir messen separat sofort, nach 64 gemischten und
nach 64 periodischen Ablenkungen bei regelmäßigem Eingang. Ohne
Ablenkung wird jeder Fall nur einmal gezählt.

Für die vier Schritte des letzten Wertreizes mitteln wir die jeweils
freigegebenen Faktoren mit dem Betrag des rohen synaptischen Beitrags
als Gewicht. Ein Faktor kann von einem früheren Maximum stammen. Bei
Gewichtssumme null wird das Paar separat gezählt und ausgeschlossen.
Pro Fall vergleichen wir auf exakt denselben Freigaben $q$ mit dem
Spiegelwert $1{,}5-q$. Wir berichten die mittleren Faktoren bei Bestätigung
und Korrektur sowie die Rangquote für stärkere Modulation bei Korrektur
(Gleichstand zählt halb). Diese Diagnose ergänzt die Verhaltensprüfung.
Ein unterschiedlicher Vorschlag belegt für sich keinen besseren Abruf.
