# Wo geht der gemeinsame Effekt verloren?

Die [Analyse der Ausgänge](direct-binding-selectivity.md) zeigte eine
Konzentration auf wenige eingehende Signale. Wir prüfen nun zwei
konkurrierende Erklärungen für die verbliebenen Fehler.

Für ein Verbpaar sei a, b, c, d jeweils die Differenz der tatsächlichen
Eingänge von Ausgang A und Ausgang B vor tanh. Die gewünschte Reihenfolge
ist positiv, negativ, negativ, positiv. Wir definieren

    μ = (a + b + c + d) / 4
    D = (a − b − c + d) / 4
    F = (|a − d| + |b − c|) / 4
    K = max(|a − d| / 2 − μ, |b − c| / 2 + μ).

Nach [MixedMargin](https://github.com/SirGator/NERVA_Math/blob/616a05d/src/NERVA/Dynamics/MixedMargin.lean)
ist der schlechteste gerichtete Abstand exakt D − K.
Mit frei wählbarem Mittelpunkt wären es D − F. Der Mittelpunkt wird nur
für die Diagnose berechnet. Alle Wortentscheidungen stammen weiterhin
aus der unveränderten direkten Architektur.

Wir ordnen jede Vierergruppe beim ersten zutreffenden Kriterium ein.

1. D ≤ 0. Die gemeinsame Antwort fehlt oder weist in die falsche Richtung.
2. D ≤ F. Die Streuung innerhalb der beiden Antworten ist zu hoch.
3. D ≤ K. Eine Verschiebung der Schwelle zwischen diesen beiden Kandidaten
   würde für die vier paarweisen Vergleiche ausreichen.
4. Eine der anderen 107 Ausgaben verdrängt trotz richtiger paarweiser
   Vergleiche ein Verb.
5. Alle vier Entscheidungen sind richtig.

Als Zusatzkontrolle bestimmen wir pro Vierergruppe die zwei inneren Quellen
mit dem größten absoluten Beitrag zur Differenz D der beiden Ausgänge.
Wir prüfen den Übertrag zwischen den zwei Beschreibungsreihenfolgen mit
demselben Tierpaar. Die Quelle wird einmal nach der anderen Reihenfolge,
einmal nach der gemessenen Reihenfolge selbst und einmal nach der
mittleren absoluten Signalstärke der anderen Reihenfolge gewählt. Als
Vergleich dienen 32 gleichverteilte Auswahlen zweier verschiedener
Quellen unter allen Kontakten zu den zwei Kandidaten. Wir messen den
verlorenen Anteil an D und die verbliebenen paarweise richtigen
Vierergruppen nach Entfernen ausschließlich des gemischten Anteils.
Es gibt keine Änderung an Training, Schwelle oder Generator. Der
Zufallsstart ist 14911. Die sechs Graphen und alle Fragen bleiben
identisch zur ersten Analyse. Dieses Nachfolgeexperiment liefert
Diagnosen an bekannten Daten und keine neue Generalisierungsprüfung.
