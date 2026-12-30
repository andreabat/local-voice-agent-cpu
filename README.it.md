> [English](README.md) | **Italiano**

# NeuTTS Mini 1 & Agente Vocale Full-Duplex (100% CPU)

Progetto locale per testare [`neuphonic/neutts-mini-1`](https://huggingface.co/neuphonic/neutts-mini-1) (discussione HN: [item 51096134](https://news.ycombinator.com/item?id=51096134)) e costruire un **agente vocale full-duplex in italiano interamente su CPU** — sia da **CLI** sia con **Voice Mode Web UI** (nessuna GPU dedicata, zero cloud, zero PyTorch).

![Voice Mode Web UI](docs/voice-mode-ui.png)

## Architettura della pipeline locale

```mermaid
flowchart LR
    MIC["Mic 16 kHz"] --> WW{"LiveKit WakeWord<br/>(ONNX opzionale)"}
    WW -->|"attivo"| VAD["Silero VAD<br/>(32 ms ONNX)"]
    VAD -->|"parlato / barge-in"| ASR["Parakeet TDT 0.6B v3<br/>o Telegram TinyASR (live)"]
    ASR --> EOU["LiveKit Turn Detector<br/>(v0.4.1-intl INT8) / EOU nativo"]
    EOU -->|"fine turno"| LLM["Ollama Streaming<br/>(qwen3:8b / qwen2.5:3b)"]
    LLM <--> TOOLS["Tool locali<br/>(ora, meteo, timer, note, Wiki)"]
    LLM -->|"coda frasi parallela"| TTS["NeuTTS Mini 1 (ggml)<br/>o Kokoro-82M (ONNX)"]
    TTS -->|"PCM 24 kHz + timestamp parole"| OUT["Speaker (CLI) /<br/>Orb WebSocket + Karaoke (Web UI)"]
```

- **Wake Word (opzionale)**: [`livekit-wakeword`](https://github.com/livekit/livekit-wakeword) (`v2.2.0` ONNX, modelli built-in `hey_jarvis` / `hey_livekit` + supporto `.onnx` custom, <1% CPU in standby)
- **VAD + Barge-in**: Silero VAD (ONNX, 32 ms/frame @ 16 kHz)
- **ASR italiano** (`--asr`):
  - `parakeet` *(default CLI)*: NVIDIA Parakeet TDT 0.6B v3 (ONNX INT8 via `onnx-asr`)
  - `tinyasr` *(default Web UI)*: [Telegram TinyASR](https://huggingface.co/TelegramMessenger/TinyASR) (`libtinyasr.so` Rust INT4, 36 MB `en-es-it-pt.tzf`, **streaming live parola-per-parola** + EOU nativo)
- **Turn Detection semantico**: [`livekit/turn-detector`](https://huggingface.co/livekit/turn-detector) (`v0.4.1-intl`, ONNX INT8) oppure EOU nativo di TinyASR (`--no-turn-detector`)
- **LLM**: Ollama locale in streaming parallelo (`think: false`, `keep_alive: 15m`, default `qwen3:8b`, alternativa veloce `qwen2.5:3b`) **oppure qualsiasi server OpenAI-compatible** (`--llm-api openai --api-base http://localhost:8080/v1` per `llama-server`, LM Studio, vLLM, MLX) + **tool calling locale & MCP**
- **TTS** (`--tts`):
  - `neutts` *(default)*: `NeuTTSMini.infer_stream` / `infer_stream_with_words` (`ggml` CPU, 24 kHz, voci stock `giulia`/`marco` + voice cloning `.mtv`)
  - `kokoro`: Kokoro-82M (ONNX CPU, voci italiane `if_sara`/`im_nicola`)

---

## 1. Prerequisiti (Hugging Face gated model)

Installa le dipendenze Python con [`uv`](https://docs.astral.sh/uv/) e scarica un modello su [Ollama](https://ollama.com/):

```fish
uv sync
ollama pull qwen3:8b
```

Il modello `neuphonic/neutts-mini-1` è **gated** su Hugging Face:

1. Accetta la licenza su https://huggingface.co/neuphonic/neutts-mini-1 (*NeuTTS Open License 1.1*).
2. Autenticati in locale:
   ```fish
   uv run hf auth login
   ```
   *(In alternativa esporta `HF_TOKEN=hf_...`)*

---

## 2. Agente vocale full-duplex (`voice_chat.py`)

### Avvio rapido
```fish
# Configurazione standard (Parakeet + LiveKit EOU + Ollama qwen3:8b + NeuTTS giulia)
uv run voice_chat.py

# Stack ultra-reattivo con TinyASR streaming live + voce clonata
uv run voice_chat.py --asr tinyasr --voice-file output/voices/mia_voce.mtv

# Modalità ultra-leggera (~120 MB speech): TinyASR streaming + EOU nativo (senza LiveKit)
uv run voice_chat.py --asr tinyasr --no-turn-detector --voice-file output/voices/mia_voce.mtv
```

### Scelta ASR, TTS, LLM e Voce
```fish
# Cambiare motore ASR (parakeet | tinyasr)
uv run voice_chat.py --asr tinyasr
uv run voice_chat.py --asr parakeet

# Cambiare modello Ollama (es. qwen2.5:3b per latenza minore)
uv run voice_chat.py --model qwen2.5:3b
uv run voice_chat.py --model qwen3:8b

# Oppure usare qualsiasi server OpenAI-compatible (llama-server, LM Studio, vLLM, MLX)
uv run voice_chat.py --llm-api openai --api-base http://localhost:8080/v1 --model local-model

# Usare una voce personalizzata (.mtv generato con record_voice.py)
uv run voice_chat.py --voice-file output/voices/mia_voce.mtv

# Confronto con Kokoro-82M (ONNX CPU, voci italiane if_sara / im_nicola)
uv run voice_chat.py --tts kokoro
uv run voice_chat.py --tts kokoro --speaker im_nicola --speed 1.05
```

### Sessioni, Audio, Barge-in e Tool
```fish
# Salvare/riprendere la cronologia conversazionale in output/sessions/<nome>.json
uv run voice_chat.py --asr tinyasr --voice-file output/voices/mia_voce.mtv --session casa

# Test senza cuffie (disabilita barge-in per evitare eco dagli speaker)
uv run voice_chat.py --speaker marco --no-barge-in

# Disabilitare i tool locali o regolare le soglie VAD/silenzio
uv run voice_chat.py --no-tools
uv run voice_chat.py --vad-threshold 0.55 --short-silence-ms 350 --long-silence-ms 1600

# Elencare e selezionare dispositivi audio
uv run voice_chat.py --list-devices
uv run voice_chat.py --input-device 9 --output-device 9
```

### Modalità Hands-Free con Wake Word (`livekit-wakeword` ONNX)
Usa i modelli streaming ONNX ufficiali di [`livekit-wakeword`](https://github.com/livekit/livekit-wakeword) (scaricati automaticamente in `~/.cache/livekit-wakeword/` al primo avvio, ~7 MB, <1% CPU in standby):

```fish
# Standby finché non pronunci "Hey Jarvis", torna in standby dopo 30s di inattività
uv run voice_chat.py --asr tinyasr --wake-word hey_jarvis

# Usa "Hey LiveKit" oppure un .onnx custom addestrato con `livekit-wakeword`
uv run voice_chat.py --asr tinyasr --wake-word hey_livekit --wake-threshold 0.50 --wake-timeout 45
uv run voice_chat.py --asr tinyasr --wake-word path/to/custom_wakeword.onnx

# Self-test offline con verifica del wake word
uv run voice_chat.py --asr tinyasr --wake-word hey_jarvis --self-test
```

### Comandi vocali istantanei (a 0 ms, senza passare dall'LLM)
Mentre parli con l'agente puoi dire direttamente:
- **"Cambia voce in Marco"** / **"Usa la voce di Giulia"** / **"Passa alla voce di <nome>"** → cambia voce al volo (cerca prima in `output/voices/*.mtv`, poi tra le voci stock).
- **"Dimentica la conversazione"** / **"Resetta la conversazione"** / **"Nuova conversazione"** → azzera la memoria (e il file sessione se attivo).
- **"Vai in standby"** / **"Riposati"** → torna subito in ascolto wake word (quando `--wake-word` è attivo).

### Tool locali + Client MCP (Model Context Protocol)
Tool locali integrati (via Ollama tool calling):
- **Data e ora**: *"Che giorno è oggi e che ore sono?"*
- **Meteo live** (Open-Meteo, senza API key): *"Che tempo fa a Milano?"*
- **Timer parlati**: *"Metti un timer di 10 secondi per il caffè"* (avvisa a voce allo scadere)
- **Note vocali** (`output/notes.json`): *"Salva una nota: comprare il latte"* / *"Leggimi le mie note"*
- **Wikipedia IT**: *"Cerca su Wikipedia chi era Alan Turing"*
- **RAG locale su documenti (`--docs path/to/folder`)**: ricerca Okapi BM25 100% CPU zero-dipendenze (tool `search_docs`, <1 ms) sui tuoi file `.md`/`.txt`/`.yaml`/`.json` o vault Obsidian:
  ```fish
  uv run voice_chat.py --asr tinyasr --docs ~/notes
  uv run voice_web.py --docs ~/notes --wake-word hey_jarvis
  ```

**Server MCP stdio esterni (`--mcp-config`)** — collega qualsiasi server MCP locale (incluso il nostro **server MCP zero-dipendenze per [Luxir](https://luxir.org)** in [`scripts/luxir_mcp_server.py`](scripts/luxir_mcp_server.py), oltre a Filesystem, Obsidian, Home Assistant, Fetch, ecc.) copiando [`mcp_servers.example.json`](mcp_servers.example.json) in `mcp_servers.json`:
```fish
# CLI con server MCP + auto-switch multilingua (IT/EN/ES/PT)
uv run voice_chat.py --asr tinyasr --auto-lang --mcp-config mcp_servers.json

# Web UI con server MCP + multilingua automatico + Wake Word
uv run voice_web.py --auto-lang --mcp-config mcp_servers.json --wake-word hey_jarvis
```

### Switch multilingua automatico (`--auto-lang`)
Con `--auto-lang`, l'agente rileva automaticamente **Italiano, Inglese, Spagnolo e Portoghese** (<0.1 ms per turno) sfruttando TinyASR (`en-es-it-pt.tzf`), LiveKit Turn Detector (`v0.4.1-intl`), Ollama e NeuTTS/Kokoro — adattando al volo sia la lingua di risposta sia la voce stock (`giulia` / `amelia` / `carmen` / `beatriz`).

### Self-test offline (verifica end-to-end senza microfono)
```fish
# Self-test con Parakeet + NeuTTS + LiveKit + Ollama + Tools
uv run voice_chat.py --self-test

# Self-test con TinyASR streaming live
uv run voice_chat.py --asr tinyasr --self-test

# Self-test con Kokoro-82M
uv run voice_chat.py --tts kokoro --self-test
```

---

## 3. Interfaccia Web locale stile "Voice Mode" (`voice_web.py`)

Web-app locale (`FastAPI` + WebSocket audio full-duplex) con:
- **Orb animata 60 FPS** reattiva al volume del microfono e della voce dell'agente
- **Sottotitoli karaoke parola-per-parola** sincronizzati con `NeuTTSMini.infer_stream_with_words()`
- **Trascrizione live** di TinyASR mentre parli
- **Echo Cancellation WebRTC del browser** + capture microfono **`AudioWorkletNode`** off-main-thread (fluido su desktop, iOS Safari e Android Chrome)
- **Voice Cloning live dal browser**: clicca **Clona voce** per registrare 6.5s o caricare un file audio (WAV/MP3/FLAC) → trascrizione automatica, codifica `.mtv` e attivazione immediata
- **Wake Word opzionale nel browser** (`--wake-word hey_jarvis`) con stato orb *Standby*, chime al risveglio e pulsante Standby/Risveglia
- **Modalità Smartphone / LAN in HTTPS (`--https`)**: genera automaticamente un certificato TLS locale (`openssl` / `mkcert`) e stampa un **QR code nel terminale** da inquadrare dal telefono
- Selettore **Voce** (`.mtv` + stock), **Modello Ollama**, log live dei **Tool** e invio testuale

```fish
# Avvia la Web UI (default: TinyASR live + NeuTTS @ http://127.0.0.1:8080)
uv run voice_web.py

# Con Wake Word hands-free + voce clonata
uv run voice_web.py --wake-word hey_jarvis --voice-file output/voices/mia_voce.mtv

# Accesso da smartphone in LAN/Tailscale via HTTPS + QR code nel terminale
uv run voice_web.py --https --wake-word hey_jarvis --port 8443

# Modalità ultra-leggera (TinyASR EOU nativo, senza LiveKit)
uv run voice_web.py --no-turn-detector --voice-file output/voices/mia_voce.mtv --port 8080
```

---

## 3b. Benchmark su CPU (`benchmark.py`)

Misurati su **AMD Ryzen 9 7940HS** (16 thread, **100% CPU**, nessuna GPU) tramite `uv run benchmark.py --runs 3`:

| Fase | Componente | Latenza | Velocità / RTF | Note |
| :--- | :--- | :--- | :--- | :--- |
| TTS | NeuTTS Mini 1 (`ggml` CPU) | TTFA **26 ms** / tot 265 ms | RTF 0.046 (**21.8x RT**) | 5.78s audio @ 24 kHz + timestamp parole |
| TTS | Kokoro-82M (ONNX CPU) | TTFA 1064 ms / tot 1064 ms | RTF 0.195 (5.1x RT) | 5.46s audio @ 24 kHz (`if_sara`) |
| VAD | Silero VAD (ONNX) | **0.12 ms** / frame (32 ms) | **276x RT** | Stateful 16 kHz mono |
| Wake Word | LiveKit WakeWord (`hey_jarvis` ONNX) | 72.0 ms / 5.8s audio | **80x RT** (<1% CPU) | 7 MB ONNX, standby streaming |
| ASR | Telegram TinyASR (Rust INT4, live) | finish **98 ms** (stream tot 790 ms) | RTF 0.137 (7.3x RT) | 36 MB `en-es-it-pt.tzf` + EOU nativo |
| ASR | NVIDIA Parakeet TDT 0.6B v3 (ONNX INT8) | 201 ms (batch) | RTF 0.035 (**28.7x RT**) | ~650 MB ONNX INT8 |
| Turn Detection | LiveKit Turn Detector (`v0.4.1-intl` INT8) | **16.2 ms** / check | EOU semantico | Qwen2.5-0.5B ONNX INT8 |
| LLM | Ollama `qwen3:8b` (streaming, `think: false`) | 1ª frase 1079 ms / tot 1583 ms | CPU | Ollama HTTP streaming locale |
| LLM | Ollama `qwen2.5:3b` (streaming, `think: false`) | 1ª frase **464 ms** / tot 701 ms | CPU | Ollama HTTP streaming locale |

Per riprodurli sulla tua macchina:
```fish
uv run benchmark.py --runs 3
```

---

## 4. Creazione e importazione voci `.mtv` (`record_voice.py`)

Le voci stock italiane di NeuTTS (`giulia`, `marco`) sono clip corte (~3s) da FLEURS. Per una voce più calda ed espressiva, crea un `.mtv` da una registrazione pulita di **6–10 secondi** *(nota: nessuna voce personalizzata è inclusa nella repository)*:

### Registrare dal microfono (trascrizione automatica con Parakeet)
```fish
uv run record_voice.py --name espressiva --seconds 6.5
```

### Creare da un file audio esistente (WAV/FLAC)
```fish
# Con trascrizione automatica
uv run record_voice.py --name mia_voce --from-file path/to/clip.wav

# Con trascrizione esatta fornita (fish shell)
uv run record_voice.py \
    --name mia_voce \
    --from-file path/to/voices/mia_voce.wav \
    --transcript (string collect < path/to/voices/mia_voce.txt)
```

### Batch import di più voci (fish shell)
```fish
for v in voce1 voce2 voce3
    set -l txt (string collect < "path/to/voices/$v.txt")
    uv run record_voice.py \
        --name $v \
        --from-file "path/to/voices/$v.wav" \
        --transcript "$txt" \
        --no-play
end
```

---

## 5. Test standalone di NeuTTS Mini 1 (`main.py` e `examples/`)

```fish
# Elenco voci built-in (22 voci in 9 lingue, senza scaricare il modello)
uv run main.py --list-speakers

# Smoke test IT/EN (genera 3 WAV in output/ con misura RTF)
uv run main.py

# Sintesi personalizzata
uv run main.py --lang it --speaker giulia --text "Ciao, questo audio è generato in locale!" --out output/prova.wav

# Streaming + timestamp parola per parola (misura TTFA)
uv run main.py --stream --words --lang it --speaker marco --text "Uno, due, tre: test di streaming locale con timestamp."

# Voice cloning diretto da CLI
uv run main.py \
    --clone path/to/voce.wav \
    --transcript "Trascrizione esatta delle parole dette nell'audio." \
    --clone-lang it \
    --save-voice output/mia_voce.mtv \
    --text "Frase generata con la voce clonata." \
    --out output/clonata.wav
```

### Script di esempio in `examples/`
- `uv run examples/01_basic_it_en.py` — Sintesi base IT/EN con `warmup()` e calcolo RTF
- `uv run examples/02_stream_and_words.py` — Streaming con misura TTFA e timestamp parole
- `uv run examples/03_voice_cloning.py <audio.wav> "<trascrizione>" [lingua]` — Clonazione voce e salvataggio `.mtv`

---

## 6. Ricompilazione libreria TinyASR (Linux + Rust/Cargo)

I file runtime di TinyASR vengono caricati da `~/.cache/tinyasr/` (`libtinyasr.so`, `models/en-es-it-pt.tzf`, `models/silero_vad.onnx`, ~39 MB totali). Compilazione e installazione in un solo comando:

```fish
./scripts/setup_tinyasr.sh
```

## Note e Licenza
- **Telemetria NeuTTS**: disabilitata negli script (`telemetry=False`). Per disabilitarla globalmente: `set -Ux NEUTTS_TELEMETRY 0` (fish) / `export NEUTTS_TELEMETRY=0` (bash).
- **Licenza**: [MIT](LICENSE) (i pesi dei modelli restano soggetti alle rispettive licenze, es. NeuTTS Open License 1.1).
