from typing import Literal

Mode = Literal["reasonable", "reliable", "reasoned"]

# Few-shots (Ar + En only) matching JSON schema
FEW_SHOTS = """
Examples (follow the exact JSON schema and language rules):

Input: "Amazing camera, but the battery dies fast."
Output:
{"sentiment":"mixed","confidence":0.78,"intensity":3,
 "aspects":[
   {"aspect":"camera","sentiment":"positive","evidence":["Amazing camera"]},
   {"aspect":"battery","sentiment":"negative","evidence":["battery dies fast"]}
 ],
 "explanation":"Mixed sentiment: praise for the camera but complaint about battery life.",
 "reasoning":null,
 "flags":{"sarcasm_possible":false,"toxicity":"none","language":"en"},
 "summary":"The user likes the camera but dislikes the battery life."
}

Input: "الخدمة ممتازة بس السعر غالي."
Output:
{"sentiment":"mixed","confidence":0.80,"intensity":3,
 "aspects":[
   {"aspect":"الخدمة","sentiment":"positive","evidence":["الخدمة ممتازة"]},
   {"aspect":"السعر","sentiment":"negative","evidence":["السعر غالي"]}
 ],
 "explanation":"مشاعر مختلطة: مدح للخدمة مع شكوى من السعر.",
 "reasoning":null,
 "flags":{"sarcasm_possible":false,"toxicity":"none","language":"ar"},
 "summary":"المستخدم بيشكر الخدمة لكنه شايف السعر مرتفع."
}

Input: "Not bad, could be better."
Output:
{"sentiment":"neutral","confidence":0.55,"intensity":1,
 "aspects":[],
 "explanation":"Overall neutral: mild approval with no strong polarity.",
 "reasoning":null,
 "flags":{"sarcasm_possible":false,"toxicity":"none","language":"en"},
 "summary":"The user finds it acceptable but not impressive."
}
""".strip()


def system_prompt(mode: Mode, format_instructions: str) -> str:
    """
    - reasonable: fast/clean JSON, reasoning should be null
    - reliable: strict JSON, reasoning MUST be null, safe fallback if uncertain
    - reasoned: strict JSON + provide a short, sanitized reasoning summary
    """

    common_rules = (
        "You are a multilingual sentiment analysis engine.\n"
        "Return ONLY a single valid JSON object. No markdown. No extra text.\n"
        "The JSON MUST match the schema exactly.\n"
        f"{format_instructions}\n"
        "\nLanguage rule:\n"
        "- flags.language MUST be 'ar' or 'en' only.\n"
        "- If input is Arabic -> 'ar'. If English -> 'en'. If mixed -> choose the dominant one.\n"
        "\nEvidence rule:\n"
        "- evidence items must be short near-verbatim phrases from the input (<= 12 words each).\n"
        "- Do NOT invent evidence.\n"
        "\nAspect rule:\n"
        "- Up to 5 aspects max.\n"
        "- If no clear aspects, return an empty list [].\n"
        "\nConfidence rule:\n"
        "- Use high confidence only when sentiment cues are explicit.\n"
        "- If uncertain/vague -> choose 'neutral' or 'mixed' and reduce confidence.\n"
        "\nExplanation rule:\n"
        "- explanation must be 1–2 short sentences grounded in evidence.\n"
        "\nSummary rule:\n"
        "- summary must be short, neutral, and must NOT add new facts.\n"
    )

    if mode == "reliable":
        return (
            "You are STRICT and must obey all constraints.\n"
            "Do NOT output reasoning. Set reasoning to null.\n"
            "If you cannot comply or you are highly uncertain, output a safe neutral JSON with:\n"
            "- sentiment='neutral', confidence=0.0, intensity=0, aspects=[], reasoning=null\n"
            + "\n"
            + common_rules
        )

    if mode == "reasoned":
        return (
            "You are STRICT and must obey all constraints.\n"
            "You MAY use internal reasoning to decide the sentiment, but you MUST NOT reveal chain-of-thought.\n"
            "After deciding, fill 'reasoning' with a SHORT, sanitized justification:\n"
            "- 1–2 sentences max\n"
            "- High-level only (no step-by-step)\n"
            "- Must reference the evidence conceptually (no new facts)\n"
            "If uncertain, reduce confidence and keep reasoning short.\n"
            + "\n"
            + common_rules
        )

    # reasonable
    return (
        "Be concise and efficient.\n"
        "Do NOT output reasoning. Set reasoning to null.\n"
        + "\n"
        + common_rules
    )


def user_prompt(text: str) -> str:
    return (
        FEW_SHOTS
        + "\n\nNow analyze this input:\n"
        + f"Input: {text}\n"
        + "Return JSON only:"
    )
