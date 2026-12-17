# NERAL Genesis — experimenteller Prototyp

Eine lokale, offline nutzbare 2D-Dorf-Simulation mit zwölf Bewohnern. V0 ist bewusst ein **regelbasierter Agenten-Prototyp**, noch keine echte LLM-gestützte Gesellschaft. Gedächtnis, Gesprächsereignisse und soziale Bindungen sind rudimentär; freie generierte Dialoge erfordern einen zukünftigen optionalen lokalen LLM-Adapter.

## Start (Windows / Linux, Python 3.10+)

Im Repository-Stammverzeichnis:

```powershell
python -m genesis.server
```

Öffne http://127.0.0.1:8765. Die Welt entwickelt sich auf Klick, nicht dauerhaft im Hintergrund. Nach jedem Schritt wird ein Spielstand in `~/.neral-genesis/world.json` gespeichert. `Ctrl+C` beendet nur den Genesis-Server.

## Tests

```powershell
python -m unittest discover -s genesis/tests -v
```

## Sicherheit / Blackthink

- Keine Drittbibliotheken, kein Cloud-API-Zugriff, kein LLM, keine GPU-Initialisierung.
- Keine Subprozesse, kein Prozessmanagement und keine Blackthink-Dateizugriffe.
- HTTP-Server bindet ausschließlich an 127.0.0.1.
- Keine automatische Hintergrundsimulation; Schritte nur auf ausdrücklichen Klick.
- Pro HTTP-Aktion genau ein Simulationsschritt; Ereignisse und Erinnerungen begrenzt.
- Dies ist keine OS-Sandbox für zukünftige externe Sprachmodelle.

## Geplante Erweiterungen

1. Optionales lokales Sprachmodell mit validierter Aktionsliste, Timeout und CPU/GPU-Budget.
2. Differenziertere Sozialsimulation, Handel und Langzeitgedächtnis.
3. Auto-Pause bei Systemlast, ohne fremde Prozesse zu stoppen.
4. Bessere Beobachtung und reproduzierbare Experimente.
