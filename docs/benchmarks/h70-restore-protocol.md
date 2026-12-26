# H70-N · Verändert die wiederhergestellte Erwartung den Abruf?

Die [Wiederherstellung im passiven Versuch](h70-forecast-memory.tsv)
verbessert die Unterscheidung zwischen Korrektur und Bestätigung in
beiden Positionen deutlich. Wir prüfen explorativ, ob dieser Eingriff
auch bei durchgehender Kopplung an die Plastizität hilft.

Wir übernehmen die Bedingungen aus dem [Verhaltenstest](h70-prediction-protocol.md).
Training und Lesekopf bleiben bei Predict. Erst zur Auswertung setzen
wir direkt nach den Fülltokens ausschließlich die Vorhersagekoeffizienten
auf den Stand unmittelbar vor den Fülltokens zurück. Dies gilt für
jeden Zweig einschließlich der Abfrage ohne neue Eingabe und für den
Versuch mit einer nachgereichten Bindung. Ab dort verarbeitet das Netz
alle Tokens wieder regulär. Die während der Ablenkung veränderten
Synapsenspuren, die Depression und die Neuronenaktivität bleiben bestehen.

Wir berichten die Unterschiede zu Predict für alle Quoten bei 16 und
64 Fülltokens. Die Bedingung ohne Fülltokens muss exakt mit Predict
übereinstimmen. Änderungen an den Entscheidungsschwellen der Hauptmessung
sind ausgeschlossen. Der Eingriff benötigt Kenntnis der Grenze und
eine Kopie der Koeffizienten. Er ist keine autonome Lösung.
