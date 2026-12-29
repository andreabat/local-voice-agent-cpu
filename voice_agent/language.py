"""Rilevamento leggero della lingua (IT / EN / ES / PT) e profili voce/prompt per auto-switch."""

from __future__ import annotations

import re

SUPPORTED_LANGUAGES = ("it", "en", "es", "pt")

NEUTTS_DEFAULT_SPEAKERS: dict[str, str] = {
    "it": "giulia",
    "en": "amelia",
    "es": "carmen",
    "pt": "beatriz",
}

KOKORO_DEFAULT_SPEAKERS: dict[str, str] = {
    "it": "if_sara",
    "en": "af_heart",
    "es": "ef_dora",
    "pt": "pf_dora",
}

LANGUAGE_LABELS: dict[str, str] = {
    "it": "Italiano",
    "en": "English",
    "es": "Español",
    "pt": "Português",
}

_STOPWORDS: dict[str, set[str]] = {
    "it": {
        "ciao", "che", "come", "stai", "sono", "sei", "siamo", "essere", "avere", "questo",
        "questa", "questi", "queste", "quello", "quella", "dove", "quando", "perché", "perche",
        "cosa", "oggi", "domani", "ieri", "grazie", "prego", "buongiorno", "buonasera", "dimmi",
        "puoi", "vorrei", "voglio", "tempo", "meteo", "ora", "ore", "giorno", "della", "dello",
        "degli", "delle", "nella", "nello", "anche", "molto", "bene", "tutto", "tutti", "mio",
        "mia", "tuo", "tua", "suo", "sua", "con", "senza", "per", "tra", "fra", "gli", "nel",
        "sul", "dal", "al", "il", "lo", "un", "una", "non", "più", "piu", "qui", "lì",
    },
    "en": {
        "hello", "hi", "hey", "the", "is", "are", "was", "were", "what", "where", "when", "why",
        "how", "who", "which", "this", "that", "these", "those", "you", "your", "my", "our",
        "they", "their", "with", "from", "about", "into", "over", "after", "before", "between",
        "could", "would", "should", "can", "will", "please", "thanks", "thank", "today",
        "tomorrow", "weather", "time", "tell", "give", "make", "set", "timer", "note", "notes",
        "search", "and", "but", "not", "for", "have", "has", "had", "do", "does", "did", "it",
    },
    "es": {
        "hola", "qué", "que", "cómo", "como", "estás", "estas", "estoy", "eres", "somos",
        "dónde", "donde", "cuándo", "cuando", "por", "para", "porque", "quién", "quien", "hoy",
        "mañana", "ayer", "gracias", "buenos", "días", "tardes", "noches", "dime", "puedes",
        "quiero", "tiempo", "clima", "hora", "horas", "día", "del", "los", "las", "una", "unos",
        "unas", "pero", "también", "tambien", "muy", "bien", "todo", "todos", "este", "esta",
        "ese", "esa", "esto", "aquí", "aqui", "con", "sin", "sobre", "más", "mas", "mi", "tu",
    },
    "pt": {
        "olá", "ola", "oi", "tudo", "bem", "você", "voce", "estou", "está", "esta", "estão",
        "estao", "sou", "somos", "onde", "quando", "porque", "quem", "hoje", "amanhã", "amanha",
        "ontem", "obrigado", "obrigada", "bom", "dia", "boa", "tarde", "noite", "pode", "quero",
        "tempo", "clima", "hora", "horas", "dos", "das", "nos", "nas", "uma", "uns", "umas",
        "mas", "também", "tambem", "muito", "todos", "este", "esse", "isso", "aqui", "com",
        "sem", "sobre", "mais", "meu", "minha", "seu", "sua", "não", "nao", "para", "pelo",
    },
}

_WORD_RE = re.compile(r"[a-zA-ZàèéìòùáíóúñçãõâêôüÀÈÉÌÒÙÁÍÓÚÑÇÃÕÂÊÔÜ']+")


def detect_language(text: str, fallback: str = "it") -> str:
    """Rileva la lingua tra it/en/es/pt in <0.1 ms; ritorna `fallback` se il testo è ambiguo."""
    fb = fallback if fallback in SUPPORTED_LANGUAGES else "it"
    lower = text.lower().strip()
    if not lower:
        return fb

    scores: dict[str, float] = {lang: 0.0 for lang in SUPPORTED_LANGUAGES}

    # Segnali ortografici molto discriminanti
    if any(ch in lower for ch in ("ñ", "¿", "¡")):
        scores["es"] += 3.5
    if any(ch in lower for ch in ("ã", "õ", "ç", "ê", "â", "ô")):
        scores["pt"] += 3.5
    if any(ch in lower for ch in ("è", "ì", "ò", "ù")):
        scores["it"] += 2.5
    if "ão" in lower or "ões" in lower or "ção" in lower:
        scores["pt"] += 3.0
    if "th" in lower or "'s" in lower or "n't" in lower or "wh" in lower:
        scores["en"] += 1.5

    tokens = _WORD_RE.findall(lower)
    for tok in tokens:
        for lang, vocab in _STOPWORDS.items():
            if tok in vocab:
                scores[lang] += 1.0

    best_lang = max(SUPPORTED_LANGUAGES, key=lambda l: scores[l])
    best_score = scores[best_lang]
    if best_score < 1.5:
        return fb

    # Margine minimo per cambiare lingua rispetto al fallback
    if best_lang != fb and (best_score - scores[fb]) < 1.0:
        return fb
    return best_lang


def system_prompt_for_language(language: str, base_prompt: str | None = None) -> str:
    """Costruisce il system prompt nella lingua richiesta per risposte naturali a voce."""
    if language == "en":
        return (
            "You are a warm, witty, spontaneous local voice assistant. "
            "Whenever the user asks for time, date, weather, a timer, notes, factual info, or any external action, "
            "you MUST call the appropriate tool every single time. "
            "When replying aloud, use 1-3 short, natural spoken English sentences with expressive punctuation, "
            "no bullet lists, no markdown, and no emojis."
        )
    if language == "es":
        return (
            "Eres un asistente de voz local cálido, cercano y espontáneo. "
            "Cuando el usuario pida hora, fecha, clima, temporizador, notas, información factual o cualquier acción externa, "
            "DEBES llamar a la herramienta adecuada cada vez. "
            "Al responder en voz alta, usa 1-3 frases cortas y naturales en español hablado, sin listas, markdown ni emojis."
        )
    if language == "pt":
        return (
            "Você é um assistente de voz local acolhedor, ágil e espontâneo. "
            "Quando o usuário pedir hora, data, clima, timer, notas, informações factuais ou qualquer ação externa, "
            "VOCÊ DEVE chamar a ferramenta apropriada todas as vezes. "
            "Ao responder em voz alta, use 1-3 frases curtas e naturais em português falado, sem listas, markdown nem emojis."
        )
    if base_prompt:
        return base_prompt
    return (
        "Sei un assistente vocale italiano caldo, empatico, brillante e spontaneo. "
        "Quando l'utente chiede ora, data, meteo, un timer, di salvare o leggere note, oppure informazioni factuali o azioni esterne, "
        "DEVI prima invocare il tool appropriato ogni singola volta (anche se l'hai già fatto nel turno precedente: senza chiamare il tool l'azione NON viene eseguita). "
        "Quando invece rispondi a voce all'utente, usa 1-3 frasi brevi e scorrevoli in italiano parlato naturale, "
        "con tono vivo e punteggiatura espressiva, senza elenchi puntati, markdown né emoji."
    )
