# Welche lokale Quellgröße hilft bei der Kontaktbildung?

Im [Übertragungsversuch](direct-local-mixing.md) wurde die innere Aktivität
x direkt für die Bildung und Anpassung einer Synapse verwendet. In der
Vorwärtsrechnung liefert die Quelle pro Gewichtseinheit vor dem Beitrag
einer temporären Spur dagegen u = x · sigmoid(−2 + 16x). Wir vergleichen
x und u. Der Pol der Quelle wird weiterhin genau einmal bei der
Bewertung berücksichtigt. Die temporären Spuren bleiben im Vorwärtslauf
aktiv. Wir verwenden für fehlende und bestehende Kontakte den gleichen
Quellwert und setzen keine Spur auf einer fehlenden Verbindung voraus.

## Festgelegter Vergleich

Wir übernehmen die gemeinsame Einstellung 7/17/3/6 aus dem letzten
Experiment. Wieder alle vier Farbfolgen und beide umgekehrten Zuordnungen,
maximal 16 Kontakte, eine Gelegenheit zur Bildung alle vier Durchgänge,
dieselben Grundströme und Regeln. Jeweils 12 Übergänge pro Durchgang.
Analog zum Tiersatz vergleichen wir auch die beiden Skalen c und a für
Cov(Quelle, c·z − f) und den Grundstrom über Mittelwert(a·z − f).
Das spätere Signal z stammt aus dem gepaarten Eingabeneuron.

1. Auswahl auf sechs Graphen 15796 bis 15801. Für beide Quellenarten
   jeweils (c,a) gleich (1,0,5), (0,5,0,5), (0,25,0,25) oder (1,1).
   Raten 0,003, 0,012 oder 0,03. Messung bei 64, 256 und 1024 Durchgängen.
2. Wahl nach vollständig richtigen Graphen, vollständigen Wörterbüchern,
   korrekten Fortsetzungen, durchschnittlicher Wahrscheinlichkeit der
   Folge beim festen Temperaturfaktor 0,09375, weniger Durchgängen,
   kleinerer Rate, kleinerem c, kleinerem a, zuletzt Vorrang für x.
3. Neue Prüfung auf 15802 bis 15821. Für die gewählte Variante sämtliche
   Kontrollen wie im [ersten Versuch](direct-local-switch-protocol.md).
   Zusätzlich Vergleich beider Quellen bei den gewählten Parametern
   sowie den bisherigen (1 und 0,5, Rate 0,003, 256 Durchgänge).
   Gleiche Einstellungen werden nur einmal ausgeführt.
4. Die Schwellen bleiben 16 von 20 vollständig gelöste Graphen und
   mindestens zwölf mehr als Zufall. Die Spezifität der I-Quellen
   erfordert 0,03 höhere mittlere Wahrscheinlichkeit richtiger Folgen
   und 14 Siege. Einen Vorteil von u gegenüber x bei den gewählten
   gemeinsamen Parametern verlangen wir bei mindestens 16 zusätzlichen
   vollständigen Folgen von 160 und mehr richtigen Folgen auf mindestens
   14 Graphen. Umgekehrt gilt dieselbe Regel für einen Vorteil von x.

Die Auswahl auf den sechs Graphen verwendet die richtige Antwort.
Weder Wachstum noch Gewichtsänderungen erhalten eine Klassenkennung,
Position oder Information über die Richtigkeit einer erzeugten Folge.
