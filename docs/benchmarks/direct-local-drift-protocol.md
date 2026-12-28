# Wo entstehen die Abweichungen zwischen CPU und CUDA?

Im [fortlaufenden Wortversuch](direct-local-live.md) wurden die
ersten abweichenden Entscheidungen gesucht. Alle geprüften Entscheidungen
stimmten überein. Die maximalen Abweichungen der Ausgabewerte lagen
bei etwa 0,03. Wir untersuchen die ersten 256 Aufgaben des bereits
gemessenen Startwertes 15934 in beiden Zuordnungen. Dies ist eine
Diagnose dieses Laufs, keine unabhängige Bestätigung.

Für die identische Folge aus 1.024 Wörtern verwenden wir die bereits
geprüften vollständigen Sätze einschließlich der richtigen Antworten.
Die vorherige Messung muss für die Ausgänge in jedem der beiden
Ausführungswege reproduziert werden. Hier werden Stimuli vorgegeben,
damit bei jeder Intervention alle weiteren Eingaben identisch bleiben.
Der Prüfstand zeichnet zusätzlich innere Aktivitäten und Zeitpunkte
lokaler Freisetzungen auf.

* Normale Ausführung und Aufzeichnung der Freisetzungen auf CPU und CUDA.
* CPU mit dem eigenen aufgezeichneten Freisetzungsmuster als
  Identitätskontrolle. Dafür müssen alle Zell- und Spurenwerte identisch
  sein. Die Quellaktivität beim letzten Freisetzungsereignis wird
  weiterhin lokal ermittelt.
* CPU mit den Zeitpunkten der GPU. Dieser Eingriff isoliert die
  Auswirkung diskreter Zeitentscheidungen auf dieselbe CPU-Rechnung.
* Eine zusätzliche CPU-Rechnung mit um genau einen darstellbaren
  FP32-Schritt erhöhter Stärke der Eingabereize.
* Dieselben Messungen ohne wirksame Spuren, mit schwächerem Schreiben
  (α = 0,026) und ohne die Abhängigkeit der Schreibregel von der
  bisherigen Spur (m = a = 0, α = 0,13).

Wir berichten Abweichungen der Aktivitäten, der Ausgabewerte und der
letzten Spuren, Anzahl abweichender Zeitpunkte sowie den ersten Tick
mit einer Abweichung über 0,00001. Änderungen der Schreibregel können
die Entscheidungen verschlechtern. Die Übereinstimmung der beiden
Rechenwege ist kein eigenes Qualitätsmaß des Modells. Zusätzlich
betrachten wir die von der konkreten Hardware unabhängige
Empfindlichkeit der lokalen Regel in reeller Arithmetik.
