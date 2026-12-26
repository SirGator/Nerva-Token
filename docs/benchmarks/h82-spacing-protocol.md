# H82 · Unregelmäßig eintreffende Ablenkungen

**Explorative Zusatzdiagnose nach der [Hauptmessung](h82.tsv).** Fast
verbessert den Abruf gegenüber Local bei weniger veränderten Kanten. End
liegt bei regelmäßigem Eingang vor beiden. Wir prüfen, wie empfindlich
die bereits trainierten Pfade auf eine Veränderung der Eingabezeiten
reagieren. Die Hauptentscheidung bleibt bestehen.

Wir verwenden alle fünf Zeitregeln mit Rechteckreiz ohne zusätzliche
Hemmung, dieselben zehn Graphen und dieselbe Kalibrierung und trainieren
die Köpfe wieder ausschließlich bei regelmäßigem Eingang. Die Tests
derselben 120 Fälle pro Graph und Ablenkungsart laufen anschließend
paarweise mit unverändertem Modell und unverändertem Kopf.

- Im Kontrolllauf beträgt der Abstand vier Schritte. Die Hauptzahlen
  für Gesamttreffer, Teilquoten und Schreibmenge müssen reproduzierbar sein.
- Im zweiten Lauf verändern wir ausschließlich die Abstände während der
  64 Ablenkungen. Von den ersten 62 Abständen sind 31 drei Schritte lang
  und 31 fünf Schritte lang. Jedes benachbarte Zweierpaar in dieser
  Aufteilung hat die Summe acht. Ein deterministischer Münzwurf pro Paar
  legt die Reihenfolge fest (SplitMix64, 11200 und 11201 für die beiden
  Folgen). Die letzten beiden Abstände bleiben vier Schritte lang.
- Alle Eingaben erzeugen weiterhin einen vier Schritte langen Reiz.
  Die Verschiebungen bewirken dadurch kurze Lücken und Überlappungen.
  Länge, Reihenfolge, Gesamtfläche, Tickzahl und Zeitpunkt der Abfrage
  bleiben gleich. Das Netz erfährt weder die Abstände noch den Zufallswert.
  Beide Umgebungen verwenden dieselben zeitlichen Verschiebungen.

Pro Modus zählen wir gewonnene und verlorene vollständige Fälle,
gelungene Korrekturen und erhaltene zweite Zuordnungen. Zusätzlich messen
wir die Stabilität des unbeteiligten Inhalts unter **beiden** Eingabezeiten
und den Anteil der ursprünglich gelösten Fälle, die weiter gelingen.
Diesen Anteil berichten wir gemeinsam mit den absoluten Treffern, weil
die ursprünglich gelösten Fälle von der Regel abhängen. Wir prüfen die
Schreibmenge je Graph gegenüber der jeweils eigenen regelmäßigen Referenz
(±10 %). Das ist eine Diagnose an denselben Graphen mit zwei konkreten
Abstandsfolgen. Es gibt keine nachträgliche Erfolgsschwelle.
