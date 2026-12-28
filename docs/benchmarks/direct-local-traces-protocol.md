# Von der ersten funktionalen Antwort zum Dauerbetrieb

Die [lange Serie](direct-local-series.md) trennt den Betrieb mit und
ohne wirksame Spuren. Bei jedem lokalen Freisetzungsereignis wird
der vorhandene Spurenwert s vollständig übernommen. Der Zuwachs ist

    e = Vorzeichen · frühere Quellaktivität · aktuelle Zielaktivität
    z = s / (0,001 + |s|)
    Δ = α · 0,225 e · sigmoid(−0,5 + 12 |e| + m |z| + a e z)
    s' = begrenze(s + Δ, −0,9, 0,9)

## Erste Prüfung mit vorhandenen Funktionen

Die letzten 40 Modelle werden für eine zusätzliche Verlaufsmessung
nachgebildet. Jeweils nach Aufgabe 1, 4, 16, 64 und 256 betrachten wir
die Spuren der Eingangsquellen, der Rückwirkung, der inneren E und I
und der neu gebildeten E und I getrennt. Wir zählen starke Spuren,
die mittlere absolute und die maximale Stärke und die Zahl der
gewichteten Änderungen ab 0,00001. Für die beobachteten Entscheidungen
müssen die Daten mit dem vorhandenen Archiv übereinstimmen.

Wir lassen die langfristigen Gewichte nach der bisherigen Ausbildung
eingefroren. Im Betrieb variieren wir α in 0,65, 0,13 und 0,026,
m in 9, 0, −4 und −12, a in 8 und −8. Gleiches neuronales Netz für
die 24 Einstellungen je Start. Kein explizites Löschen und kein
Einbau neuer Mechanismen. Dieselbe Folge über 256 Aufgaben. Ein
Test auf eine spätere Verschlechterung verlängert sie für die
gewählte Einstellung auf 2.048 Aufgaben.

Die Auswahl auf 15908 bis 15913 verwendet nur Varianten, bei denen
alle Modelle weiterhin mindestens einen Kontakt mit |s| ≥ 0,01 nach
256 Aufgaben und eine Änderung |Δ| ≥ 0,00001 in Aufgaben 65 bis 256
aufweisen. Die Werte sollen eine versehentliche Stilllegung erkennen.
Sie belegen keinen Nutzen der Spuren. Wir wählen nach vollständig
richtigen Graphen über beide Zuordnungen, richtigen Folgen der letzten
64 Aufgaben, allen richtigen Folgen, mittlerem kleinsten Vorsprung bei
den richtigen Zielwerten, größerem α, größerem m und größerem a.
Die beiden Zielwerte werden wie in der langen Serie ermittelt.

Prüfung auf 15914 bis 15933 mit bisheriger Regel, ausgewählter
Einstellung, jeweils nur verändertem α bzw. nur geänderten
Koeffizienten und Löschkontrolle. Identische Varianten entfallen.
Pro Modell wieder 256 Aufgaben. Für die gewählte Variante zusätzlich
2.048 Aufgaben ab Ruhe. Mindestens 16 von 20 vollständig gelöste
Graphen für jede Länge, Aktivitätsprüfung auf allen Kurzläufen wie
in der Auswahl und wenigstens 14 gewonnene Graphen gegenüber der
ursprünglichen Regel. Bei einem Gleichstand in der Ausgabe zählen
alle folgenden Aufgaben als falsch. Wir berichten die Richtung
des Effekts, auch wenn die Kriterien verfehlt werden.
