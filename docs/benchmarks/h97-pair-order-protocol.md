# H97 · Verteilung der Gegenbeispiele auf Trainingsbatches

Vor der Messung festgelegt. Wir prüfen, ob der native Fast-Kopf das
Tierverb durch die Anordnung der [H94-Geschichten](h94-corpus.md)
besser lernt. Das Training verwendet ausschließlich die ungewichtete
Vorhersage aller 22 Ziele pro Geschichte. Wie in [H95](h95.md)
startet jede Geschichte aus dem Ruhezustand.

- **Shuffle** mischt die 256 Geschichten zu Beginn jeder Epoche wie
  in H95. Wir permutieren die vorherige Reihenfolge mit Fisher-Yates
  und demselben SplitMix64-Strom ab Seed 94100.
- **Paired** ordnet die 128 Gegenbeispielpaare nach ihrem ersten
  Erscheinen in genau diesem Shuffle. Die zuerst gesehene Variante
  steht jeweils vorne. Je zwei vollständige Paare bilden ein Update.
- **Split** nimmt dieselben vier Paare wie Paired je zwei Updates.
  Zunächst kommen alle vier ersten, dann alle vier zweiten Varianten.
  Der Inhalt jedes Blocks von acht Geschichten bleibt identisch.

Fast verwendet 1.000 Neuronen, vier Schichten, Grad 16, vier Ticks,
Schreibskala 0,65 und die Lernraten aus H95. Seeds 13501–13503.
Je Arm und Seed ergeben 16 Epochen mit 64 Viererbatches 1.024 Updates
und 90.112 Trainingsziele. Zu allen Bedingungen gehören dieselben 64
Validierungs- und dieselben 64 separaten Testgeschichten. Die Validierung
nach jeweils 256 Updates beeinflusst das Training nicht.

Primär zählen wir nach dem letzten Update auf dem Test die Paare
mit beiden richtigen Verbvorhersagen über alle 135 Tokens. Ein
praktischer Zugewinn liegt für diesen Pilot vor, wenn Paired bei jedem
Seed mindestens vier von 32 Paaren mehr als Shuffle und mindestens
vier mehr als Split löst. Deskriptiv berichten wir Einzelvorhersagen,
Wechsel der Antwort, Präferenz für das richtige gegenüber dem anderen
Verb in beiden Varianten, Treffer unter den acht Verben und mittleren
Verlust in Nats je Ziel. Abschließend setzen wir bei denselben
trainierten Gewichten die Schreibskala für den gesamten Test auf null.
Die Shuffle-Ergebnisse müssen die archivierte H95-Referenz mit
Einheitsgewicht reproduzieren.
