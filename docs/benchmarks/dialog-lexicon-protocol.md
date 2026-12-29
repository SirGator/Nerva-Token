# Die beiden Stellen eines neuen Namens mit gemeinsamem Vokabular

Die [reine Bytevariante](dialog-identifiers.md) löste kein
unbekanntes Namenspaar vollständig. Wir verwenden dieselben
Trainingszeilen und denselben Prüfsatz mit 32 reservierten
Buchstabenpaaren und acht Rechenarten. Die Fragen bleiben
unverändert. Für die Wortzerlegung werden diesmal ausschließlich
die 5.376 in beiden Trainingsmengen identischen Zeilen herangezogen.
Anschließend werden alle 8.064 Zeilen mit demselben Vokabular von
514 direkten Ports je Richtung verarbeitet. Keine zusätzlichen
Merkmale oder Ausgabematrizen. Die ersten 258 Identitäten sind
die beiden Dialogbegrenzungen und die Bytes.

Im vorab geprüften Inventar zerfallen 60 von 64 reservierten
Namen in zwei Buchstaben. `an`, `da`, `de` und `du` sind auch als
ein Stück kodierbar. Der primäre Vergleich zählt alle 256 Paare,
der zusätzliche Vergleich die 224 mit zwei einzelnen Buchstaben
in beiden Reihenfolgen. Für `twin` werden im Training zwei gleiche
Buchstaben kombiniert, für `pair` zwei verschiedene. Die Antwort
muss als vollständiger Ausdruck mit richtigem Namen, Zahl und
Operation bei beiden Eingabereihenfolgen stimmen. Für einen Hinweis
auf Übertragung verlangen wir erneut mindestens 26 zusätzliche
Paare und mindestens 160 von 256 Treffern bei `combination`.

Start 16464, 18 Epochen, 4.536 Updates, 32 Folgen je Batch.
Gleiche Reihen wie beim Bytevergleich. `--cuda-interleave` verwendet
die [geprüfte Anordnung](dialog-interleave.md) der GPU-Puffer.
Die Wortverschmelzungen ändern die Übergangszahlen. Je Epoche sind
es 322.392 bzw. 322.542 und 53.452 bzw. 53.527 Ziele. Wir kontrollieren
den Wortschatz und die Trainingszeilen, die genauen Tokenzahlen sind
leicht verschieden. Die mit den Wortbestandteilen verbundene
Graphgröße unterscheidet sich von der reinen Bytevariante. Daher
bleibt ein Vergleich zwischen beiden Versuchen beschreibend.
