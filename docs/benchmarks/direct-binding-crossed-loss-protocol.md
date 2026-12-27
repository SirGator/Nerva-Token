# Kann das Training die Abhängigkeit von beiden Ortswörtern herstellen?

Im [Vierervergleich](direct-binding-square.md) ändern sowohl die erste
Ortszuordnung als auch die Nachfrage den Logitvektor. Die Wechselwirkung
an den zwei entscheidenden Ausgabezellen bleibt schwach. Nun trainieren
wir mit Vierergruppen. Im Betrieb sieht das Netz jede Frage einzeln,
unverändert über die 109 direkten Eingabe- und Ausgabeneuronen.

## Daten

Aus den 96 Trainingszuordnungen und 16 Satzrahmen bilden wir je
eine Gruppe. Zuerst steht „Am Tor“, dann „Am Bach“. Jede dieser
1.536 Szenen bekommt zwei verschiedene erste Nachfragen. Für zwei
weitere Zeilen wechseln die ersten beiden Ortswörter ihre Plätze.
Die Tiere und die zugehörigen Verben der Vorstellung behalten ihre
Reihenfolge. Die Tierlaute der Antworten werden passend vertauscht.
Die Umkehrung der Tierpaare bleibt im Trainingssplit. Dabei entstehen
auch neue Kombinationen aus Ortswort und Verb der Vorstellung.

Die Gruppe ist ein Batch. Alle vier Beispiele laufen mit unabhängigen
Zuständen. Der Datenstart 14700 mischt die Gruppen je Durchgang.
Wir verwenden einmal alle kurzen und dann alle vollen Fassungen,
insgesamt 3.072 Updates und 344.064 Übergänge. Die vier Varianten
einer Szene trainieren in **jeder** Bedingung zusammen. Wir isolieren
so die zusätzliche Verlustfunktion bei gleichen Daten. Frühere
Versuche mit anderen Batches dienen der Einordnung.

## Verlust beim ersten Tierlaut

Die normale Kreuzentropie gewichtet weiterhin beide Verbpositionen
achtfach. Für die zusätzliche Aufgabe vergleichen wir die richtige
Verteilung der beiden Laute a,b,b,a mit der vertauschten Verteilung
b,a,a,b. Wir verwenden die Logits des regulären Graphen und die
[Wechselwirkung J](direct-binding-square-protocol.md).

\[
L = \frac{\sum_i w_i L_i + \lambda \log(1+\exp(-J/T))}
         {\sum_i w_i+\lambda}.
\]

Nur wenn die beiden Tiere verschieden sind, kommt das Zusatzgewicht
hinzu. Das zusätzliche T wirkt ausschließlich beim Training auf den
Kontrast. Die Softmax-Temperatur der Ausgabeneuronen bleibt 0,08.
Als paarweise Kontrolle vergleichen wir zwei unabhängige
Zweierkontraste mit je halbem Zusatzgewicht.

| Kürzel | Zusatzgewicht je Gruppe | T | Vergleich |
|---|---:|---:|---|
| four | 0 | — | Kreuzentropie |
| four-pairs | 32 | 1 | zwei Paare |
| four-joint | 32 | 1 | vier Zeilen gemeinsam |
| four-sharp | 32 | 0,1 | vier Zeilen gemeinsam |
| four-strong | 320 | 0,1 | vier Zeilen gemeinsam |

Jede Variante startet mit 1.000 Zellen, 16.000 Synapsen,
gemeinsamer Eigenrekurrenz und Start 14701 auf der CPU. Wir
vergleichen drei und sechs Schritte. Drei erhält beide passenden
Tiere häufig, sechs lieferte das größte mittlere J. Wir zählen
wieder vollständige freie Fragepaare, einzelne vollständige
Fortsetzungen und die Verb-NLL in dieser Priorität. Getrennt messen
wir die Änderungen des ersten Lauts und die beidseitig richtige Wahl.
Bei weniger als 68 der 96 vollständigen Paare bleiben die Testdaten
geschlossen. Die Auswahl der relativen Gewichte ist explorativ.
