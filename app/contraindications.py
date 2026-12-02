"""Conditions the customer states about themselves, checked against what each
product's own information says. Found Oct 21 by telling the live bot about
a condition and asking for a recommendation:
  - "I have a fever and stomach ulcer" and "I'm on warfarin and have a
    headache and fever" were both offered Ibuprofen 200mg Tablets, whose
    product information says it is not recommended for people with a history
    of stomach ulcers;
  - "I have high blood pressure and a stuffy nose" was recommended
    Pseudoephedrine, whose information says it is not recommended for high
    blood pressure ("However, please note..." was the model's own addition);
  - "I'm allergic to ibuprofen" did not stop the deterministic lists from
    containing it.
Every rule below comes from the knowledge base's own Warnings sections (cited
in the reason), except two that are plain logic rather than medical claims: a
stated allergy to an ingredient excludes products containing it, and a
condition the knowledge base is silent on (blood thinners) is reported as "not
covered — ask a pharmacist" rather than judged. Dependency-free on purpose.
"""

import contextvars
import re

from app import age_hints, red_flags

_NEGATION_RE = re.compile(
    r"\b(?:no|not|never|without|nor|neither|isn['’]t|aren['’]t|don['’]t|doesn['’]t|didn['’]t|hasn['’]t|haven['’]t|free\s+of|history\s+of\s+no)\b|n['’]t\b",
    re.IGNORECASE,
)
# A negation reaches only to the end of its clause. "I don't know why but I have an
# ibuprofen allergy" must still count as an allergy: missing a real allergy is the
# unsafe direction (found Nov 9).
_CLAUSE_BREAK_RE = re.compile(r"\bbut\b|\bhowever\b|\bthough\b|\balthough\b|[,;.!?]", re.IGNORECASE)


def _negated(context: str) -> bool:
    """True when the text just before a condition negates it, within its clause."""
    clause = _CLAUSE_BREAK_RE.split(context)[-1]
    return bool(_NEGATION_RE.search(clause))


_NEGATION_LOOKBACK = 25

CHILD_CUE = (
    r"\(child\)|\b(?:child|kid|kids|toddler|baby|babies|infant|newborn)\b"
    r"|\bchildren\b(?![\'\u2019]s\s+(?:paracetamol|cold|cough|syrup|medicine|medication|product|fever|park|hospital|ward|school|welfare|day|home|clinic|centre|center|museum|library|road|street|lane))"
)

# condition -> (label shown to the customer, pattern)
_CONDITIONS = {
    "ulcer": ("a stomach ulcer", r"\b(?:stomach|peptic|gastric|duodenal)\s+ulcers?\b|\bulcers?\b"),
    "kidney": ("kidney problems", r"\bkidney\s+(?:problems?|disease|failure|issues?|stones?|damage|patient|transplant|trouble|infection)\b|\brenal\b|\bdialysis\b|\bckd\b"
               # "bad kidneys", "my kidneys are weak" (Nov 10: neither was recognised)
               r"|\b(?:bad|weak|poor|failing|damaged|failed)\s+kidneys?\b|\bkidneys?\s+(?:are|is|have|has)\s+(?:been\s+)?(?:bad|weak|poor|failing|damaged|failed)\b"),
    "heart": ("a heart condition", r"\bheart\s+(?:disease|condition|conditions|problems?|failure|attack|issues?)\b|\bcardiac\b|\bangina\b|\barrhythmia\b|\bpacemaker\b"
              r"|\bheart\s+(?:patient|surgery|trouble|stent|bypass|ailment|valve)\b|\b(?:weak|bad)\s+heart\b|\bbypass\s+surgery\b|\bcoronary\b"),
    "high_bp": ("high blood pressure", r"\bhigh\s+blood\s+pressure\b|\bhypertensi(?:on|ve)\b|\bhigh\s+bp\b|\bbp\s+(?:is\s+)?high\b"),
    "thyroid": ("a thyroid condition", r"\bthyroid\b|\bhyperthyroid\w*|\bhypothyroid\w*|\bgraves\b"),
    "pregnant": ("pregnancy", r"\bpregnan\w*|\bexpecting\b|\btrimester\b"),
    "asthma": ("asthma", r"\basthma\w*|\bemphysema\b|\bcopd\b"),
    # not "non-smoker", and not "I quit smoking" / "stopped smoking" / "gave up smoking" (found Nov 26)
    "smoker": ("a smoker's cough", r"(?<!non-)\bsmoker\w*|(?<!quit )(?<!quitting )(?<!stopped )(?<!up )\bsmoking\b|\bi\s+smoke\b"),
    "liver": ("liver problems", r"\bliver\s+(?:problems?|disease|damage|issues?)\b|\bcirrhosis\b|\bhepatitis\b"),
    "alcohol": ("regular alcohol use", r"\bdrinks?\s+(?:alcohol\s+)?(?:daily|regularly|heavily|a\s+lot)\b|\bheavy\s+drinker\b|\balcoholic\b|\bdrink\s+(?:alcohol\s+)?every\s+day\b"),
    "maoi": ("an MAOI antidepressant", r"\bmaoi\b|\bphenelzine\b|\bselegiline\b|\btranylcypromine\b|\bmoclobemide\b"),
    "antidepressant": ("an antidepressant", r"\bantidepressants?\b"),
    "nsaid_use": ("another anti-inflammatory", r"\b(?:taking|on|using|use|used|takes|took|take)\s+(?:an?\s+)?(?:aspirin|naproxen|diclofenac|nsaids?|ibuprofen|brufen|advil|nurofen|motrin|aleve|voltaren|ecosprin|disprin|combiflam|ketorolac|mefenamic(?:\s+acid)?)\b"),
    "paracetamol_use": ("other paracetamol", r"\b(?:taking|on|using|took|take)\s+(?:some\s+|other\s+|more\s+)?(?:paracetamol|acetaminophen|crocin|dolo|panadol|tylenol|calpol|combiflam)\b"),
    "blood_thinner": ("a blood thinner", r"\bwarfarin\b|\bblood[\s-]+thin(?:ners?|ning)\b|\banticoagulants?\b|\bclopidogrel\b|\bapixaban\b|\brivaroxaban\b|\bheparin\b"
                      # brand names people actually type (Nov 10)
                      r"|\b(?:eliquis|xarelto|coumadin|plavix|pradaxa|dabigatran|edoxaban|ticagrelor|brilinta|prasugrel)\b"),
    # age_hints.py appends "(child)" for "my 5 year old", "my son", "6 months old"...
    # "Children's Paracetamol Syrup" / "children's medicine" name a PRODUCT, not the patient
    # (found Nov 17: after "Ask Assistant" on the children's syrup, an adult's ibuprofen
    # order was refused with "you mentioned a child").
    "child": ("a child", CHILD_CUE),
    "gi_bleed": ("stomach bleeding", r"\b(?:stomach|gastric|gi|gastrointestinal|intestinal)\s+bleed(?:ing|s)?\b|\bbleeding\s+(?:in\s+(?:my\s+)?)?stomach\b"),
}
_COMPILED = {key: (label, re.compile(pattern, re.IGNORECASE)) for key, (label, pattern) in _CONDITIONS.items()}

_NOT_RECOMMENDED = "our product information says it isn't recommended in that case without a doctor's advice"
_CONSULT = "our product information says to consult a doctor or pharmacist first in that case"
_NOT_COVERED = "our product information doesn't cover that, so please check with a pharmacist before taking it"

# (condition, product id, "exclude" | "note", reason template)
_RULES = [
    ("ulcer", "fev-003", "exclude", _NOT_RECOMMENDED),
    ("kidney", "fev-003", "exclude", _NOT_RECOMMENDED),
    ("heart", "fev-003", "exclude", _NOT_RECOMMENDED),
    ("pregnant", "fev-003", "exclude", "our product information says to avoid it during pregnancy unless a doctor advises otherwise"),
    ("nsaid_use", "fev-003", "exclude", "our product information says not to combine it with other anti-inflammatories"),
    ("blood_thinner", "fev-003", "exclude", _NOT_COVERED),
    ("gi_bleed", "fev-003", "exclude", _NOT_COVERED),
    # The ibuprofen text gives an adult dose only (found Nov 12: an order for "my 6
    # month old" went through).
    ("child", "fev-003", "exclude", "our product information gives an adult dose only for it, so I can't confirm it is suitable for a child"),
    ("asthma", "fev-003", "note", _NOT_COVERED),
    ("heart", "col-002", "exclude", _NOT_RECOMMENDED),
    ("high_bp", "col-002", "exclude", _NOT_RECOMMENDED),
    ("thyroid", "col-002", "exclude", _NOT_RECOMMENDED),
    ("heart", "col-003", "exclude", _NOT_RECOMMENDED),
    ("high_bp", "col-003", "exclude", _NOT_RECOMMENDED),
    ("paracetamol_use", "col-003", "exclude", "it already contains paracetamol, and our product information warns against doubling up"),
    ("kidney", "col-001", "note", _CONSULT),
    ("asthma", "col-005", "exclude", _NOT_RECOMMENDED),
    ("smoker", "col-005", "exclude", _NOT_RECOMMENDED),
    ("maoi", "col-004", "exclude", "our product information says it must not be combined with MAOI antidepressants"),
    ("antidepressant", "col-004", "note", "our product information says not to combine it with certain antidepressants (MAOIs) — check yours with a pharmacist"),
    ("liver", "fev-001", "note", _CONSULT),
    ("liver", "fev-002", "note", _CONSULT),
    ("alcohol", "fev-001", "note", _CONSULT),
    ("alcohol", "fev-002", "note", _CONSULT),
    ("paracetamol_use", "fev-001", "exclude", "our product information says not to combine it with other paracetamol products"),
    ("paracetamol_use", "fev-002", "exclude", "our product information says not to combine it with other paracetamol products"),
    ("paracetamol_use", "fev-004", "exclude", "our product information says not to combine it with other paracetamol products"),
]

# Ingredient / brand words -> product ids containing that ingredient.
_PARACETAMOL = ("fev-001", "fev-002", "fev-004", "col-003")
_ALLERGY_TERMS = [
    (r"ibuprofen|nsaids?|aspirin|brufen|advil|motrin|anti-?inflammator\w*", ("fev-003",)),
    (r"paracetamol|acetaminophen|tylenol|panadol|crocin|dolo|calpol", _PARACETAMOL),
    (r"cetirizine|zyrtec", ("col-001",)),
    (r"antihistamines?", ("col-001", "col-003", "col-006")),
    (r"pseudoephedrine|sudafed", ("col-002",)),
    (r"decongestants?", ("col-002", "col-003")),
    (r"phenylephrine", ("col-003",)),
    (r"chlorpheniramine", ("col-003", "col-006")),
    (r"guaifenesin", ("col-005",)),
    (r"dextromethorphan", ("col-004", "col-006")),
]
_ALLERGY_RES = [(re.compile(p, re.IGNORECASE), ids) for p, ids in _ALLERGY_TERMS]
# The span after "allergic" must stay inside ONE statement. It used to run 60
# characters across a newline into the NEXT message, so "I'm allergic to
# ibuprofen" followed by "order Paracetamol 500mg Tablets" refused the paracetamol
# order with "you mentioned an allergy to paracetamol" (found Nov 3 by a harness
# case). It now stops at a line break and at words that start a new request.
_ALLERGY_PHRASE_RE = re.compile(
    r"\ballerg(?:ic|y|ies)\b(?:(?!\b(?:but|then|so|however|order|buy|purchase|want|ship|deliver|please)\b)[^.!?;\n]){0,60}",
    re.IGNORECASE,
)
# "<words> allergy" ("paracetamol allergy"). The first version was ONE regex,
# ([A-Za-z\-/ ]{3,40}?)\s+allergy\b, which is QUADRATIC on a long run of spaces or
# letters: 0.14 s at 1,000 characters, 0.55 s at 2,000, 2.3 s at 4,000 (the longest
# message the API accepts), and it runs several times per request over the whole
# conversation. The cheap keyword is found first and only a bounded window before it
# is examined (found Nov 9 by timing every handler on hostile input).
_ALLERGY_KEYWORD_RE = re.compile(r"\ballerg(?:y|ies)\b", re.IGNORECASE)
_ALLERGY_SUBJECT_RE = re.compile(r"([A-Za-z\-/ ]{3,40}?)\s+$")
_ALLERGY_WINDOW = 60


# "can I take ibuprofen and paracetamol together" ASKS about a medicine; it does
# not say the customer takes it. Found Nov 1 by the harness: that question set the
# "taking another anti-inflammatory" condition, and a later order for Ibuprofen in
# the same session was refused with "you mentioned another anti-inflammatory".
# For the current-medication conditions a question or an intention ("can I take",
# "safe to take", "I want to take") is not a statement.
_QUESTION_PREFIX_RE = re.compile(
    r"(?:\b(?:can|could|should|may|would|will|do|does|shall)\s+(?:i|we|you)\s+|\bto\s+|\b(?:if|whether)\s+(?:i|we)\s+"
    # An INTENTION is not a statement either: "I'll take ibuprofen", "let me take it", "I should take it",
    # "gonna take it" were read as already taking another anti-inflammatory and the order was refused
    # (found Dec 2). "I take / I'm taking / I took" remain statements of use.
    r"|\bi(?:'ll|'d|\s+will|\s+would|\s+should|\s+could|\s+might|\s+may|'m\s+going\s+to|\s+am\s+going\s+to)\s+|\blet\s+me\s+|\b(?:gonna|wanna)\s+|\bhow\s+about\s+(?:i\s+)?)$",
    re.IGNORECASE,
)
_STATEMENT_ONLY_KEYS = {"nsaid_use", "paracetamol_use"}


def _same_message_before(text: str, start: int) -> str:
    """The few characters before a match, from the SAME message only. The text
    scanned is the customer's messages joined by newlines, and the lookback used
    to cross a line break: "I can't breathe" followed by "I'm allergic to
    ibuprofen" read the allergy as negated ("can't ... allergic"), so an ibuprofen
    order went through (found Nov 3 by the stateful fuzz)."""
    return text[max(0, start - _NEGATION_LOOKBACK): start].rsplit("\n", 1)[-1]


_NOW_FINE_RE = re.compile(r"^\s*(?:is|are|was|were)\s+(?:fine|ok|okay|healthy|normal|gone|cured|better|under\s+control)\b", re.IGNORECASE)


def _unnegated(pattern: re.Pattern, text: str, statement_only: bool = False) -> bool:
    for match in pattern.finditer(text):
        before = _same_message_before(text, match.start())
        if _negated(before):
            continue
        # "my asthma is fine thanks": the condition is named but described as not a problem
        if _NOW_FINE_RE.match(text[match.end(): match.end() + 30]):
            continue
        if statement_only and _QUESTION_PREFIX_RE.search(before):
            continue
        return True
    return False


# Who the medicine is for can change mid-conversation: "my baby has a fever" ... "what
# about for adults?" is now about an adult. A LATER message that says adult/myself
# ends the child condition (found Nov 13: after "child", "what about for adults?" still
# warned that ibuprofen was "not for a child" while recommending it).
_ADULT_CUE_RE = re.compile(r"\badults?\b|\bmyself\b|\bfor\s+me\b|\bgrown[\s-]?ups?\b|\bfor\s+yourself\b", re.IGNORECASE)


def _child_still_applies(text: str) -> bool:
    lines = text.split("\n")
    child_at = [
        i for i, line in enumerate(lines)
        if _unnegated(_COMPILED["child"][1], line) or age_hints.states_a_child(line)
    ]
    if not child_at:
        return False
    adult_at = [i for i, line in enumerate(lines) if _ADULT_CUE_RE.search(line) and not _negated(line[: _ADULT_CUE_RE.search(line).start()][-_NEGATION_LOOKBACK:])]
    return not adult_at or max(adult_at) <= max(child_at)


def conditions_in(text: str) -> set[str]:
    """The condition keys the text states (negated mentions are ignored; for the
    current-medication keys a question is not a statement)."""
    found = {
        key for key, (_, pattern) in _COMPILED.items()
        if key != "child" and _unnegated(pattern, text, statement_only=key in _STATEMENT_ONLY_KEYS)
    }
    if _child_still_applies(text):
        found.add("child")
    return found


def allergic_product_ids(text: str) -> dict[str, str]:
    """product id -> the allergy phrase that excludes it. A negated allergy
    ("I'm not allergic to ibuprofen") excludes nothing."""
    found: dict[str, str] = {}
    for start, span in _allergy_spans(text):
        before = _same_message_before(text, start)
        keyword_at = span.lower().find("allerg")
        inside_before = span[: max(keyword_at, 0)]
        # Check the text before the span AND the words inside it before the keyword
        # TOGETHER: an apostrophe splits "don't" across the boundary (the span
        # starts at "t have a paracetamol"), so "I don't have a paracetamol
        # allergy" used to count as a paracetamol allergy (found Nov 9; the old
        # code had the same bug).
        if _negated(before + inside_before):
            continue
        for pattern, ids in _ALLERGY_RES:
            hit = pattern.search(span)
            if hit:
                for product_id in ids:
                    found.setdefault(product_id, hit.group(0).lower())
    return found


def _allergy_spans(text: str) -> list[tuple[int, str]]:
    """(start index, text) of every allergy statement: "allergic to X ..." after
    the keyword, and "X allergy" before it (bounded window, same line only)."""
    spans = [(m.start(), m.group(0)) for m in _ALLERGY_PHRASE_RE.finditer(text)]
    for keyword in _ALLERGY_KEYWORD_RE.finditer(text):
        window_start = max(0, keyword.start() - _ALLERGY_WINDOW)
        window = text[window_start: keyword.start()]
        subject = _ALLERGY_SUBJECT_RE.search(window)
        if subject:
            spans.append((window_start + subject.start(1), f"{subject.group(1)} {keyword.group(0)}"))
    return spans


def label(condition: str) -> str:
    return _COMPILED[condition][0]


def concerns(text: str) -> dict[str, list[tuple[str, str]]]:
    """product id -> [(mode, reason sentence), ...] for everything the text
    states about the customer. Mode is "exclude" or "note"."""
    result: dict[str, list[tuple[str, str]]] = {}
    for condition in conditions_in(text):
        for rule_condition, product_id, mode, template in _RULES:
            if rule_condition == condition:
                reason = template.format(c=label(condition)) if "{c}" in template else template
                result.setdefault(product_id, []).append((mode, f"you mentioned {label(condition)}, and {reason}"))
    for product_id, phrase in allergic_product_ids(text).items():
        result.setdefault(product_id, []).append(
            ("exclude", f"you mentioned an allergy to {phrase}, which it contains")
        )
    return result


# The text of the message being handled right now. start_order runs while a
# turn is in progress, before that turn's messages are saved to the session
# history, so "I have an ulcer, order Ibuprofen 200mg Tablets" would otherwise
# not be seen by it.
_current_text: contextvars.ContextVar[str] = contextvars.ContextVar("current_text", default="")


def set_current_text(text: str) -> None:
    _current_text.set(text or "")


# Text the SYSTEM puts inside the stored user message is not the customer's words:
#   "[Image analysis: ...]"  what the photo-reading step saw — a photo of an ibuprofen box
#                            carries the box's own warnings (ulcers, kidney, heart,
#                            pregnancy, "keep away from children"); read as the customer's
#                            conditions, ordering the medicine they had photographed was
#                            refused with "you mentioned kidney problems" (found Nov 18);
#   "[Detected a ... Matching catalog products: ...]" / "[Clarify: ...]"  hints injected for
#                            the model, which list product descriptions such as "formulated
#                            for children" and so made the child condition true.
_SYSTEM_NOTE_RE = re.compile(
    r"\[(?:Image analysis|Detected a|Clarify|Photo attached)\b.*?\](?=\s*(?:\n|$))", re.DOTALL | re.IGNORECASE
)


def without_system_notes(text: str) -> str:
    return _SYSTEM_NOTE_RE.sub(" ", text or "")


def without_addresses(text: str) -> str:
    """A street address is not the customer's medical history: "Child Welfare Road 6", "Baby Street 2",
    "22 Asthma Lane", "Thyroid Street 7" each read as a condition (found Nov 26), and the address is
    stored in the history, so a customer who lives on Baby Street would have been refused ibuprofen at
    the last step with "you mentioned a child"."""
    return red_flags._ADDRESS_PARTS_RE.sub(" ", text or "")


# A question that names no person is about the medicine, not about the customer: "what is a blood
# thinner", "can pregnant women take cetirizine", "do you sell blood thinners", "is ibuprofen safe for
# asthma" each counted as the customer's own condition and would refuse their order later (found
# Nov 27). A statement always has a person in it ("I have asthma", "my wife is pregnant"), so
# anything with one is kept, question or not.
_QUESTION_START_RE = re.compile(
    r"^\s*(?:what|why|how|is|are|can|could|does|do|should|will|would|which|who|tell\s+me|explain|show|list|any)\b", re.IGNORECASE
)
_PERSON_WORD_RE = re.compile(
    r"\b(?:i|i'm|i've|i'd|i'll|me|my|mine|myself|we|our|us|he|she|they|his|her|him|them|himself|herself|"
    r"son|daughter|baby|child|kid|husband|wife|mother|father|mom|mum|dad|friend|patient|brother|sister|grandmother|grandfather)\b",
    re.IGNORECASE,
)


def _is_a_question_about_the_medicine(text: str) -> bool:
    stripped = text.strip()
    return (stripped.endswith("?") or bool(_QUESTION_START_RE.match(stripped))) and not _PERSON_WORD_RE.search(stripped)


def stated_text(history_user_texts: list[str]) -> str:
    texts = [without_addresses(without_system_notes(t)) for t in [*history_user_texts, _current_text.get()]]
    return "\n".join(t for t in texts if not _is_a_question_about_the_medicine(t))


_RECOMMENDING_RE = re.compile(
    r"\((?:fev|col)-\d{3}\)|would be a good fit|would you like to (?:place (?:an )?)?order|which one would you like|\bi(?:'d| would)?\s+recommend",
    re.IGNORECASE,
)
_BULLET_RE = re.compile(r"^\s*[-*]\s+.*\((?:fev|col)-\d{3}\)")


def is_recommendation(reply: str) -> bool:
    return bool(_RECOMMENDING_RE.search(reply))


def refusal_for(product: dict, user_text: str) -> str | None:
    """Why this product shouldn't be ordered for this customer, or None."""
    reasons = [r for mode, r in concerns(user_text).get(product["id"], []) if mode == "exclude"]
    if not reasons:
        return None
    return (
        f"I can't set up an order for {product['name']}: {reasons[0]}. "
        f"Please check with a doctor or pharmacist first — I'm happy to look at other options."
    )


def screen_reply(reply: str, user_text: str, catalog: list[dict]) -> tuple[str, set[str]]:
    """Removes from a recommendation the products this customer's stated
    conditions rule out, and adds a note for the ones that need care. Works on
    the finished reply, so it covers the deterministic lists and the model's
    own prose alike. Returns (reply, ids that were excluded)."""
    conc = concerns(user_text)
    if not conc or not _RECOMMENDING_RE.search(reply):
        return reply, set()

    lower = reply.lower()
    named = [p for p in catalog if re.search(rf"\b{re.escape(p['id'])}\b", lower) or p["name"].lower() in lower]
    excluded = {p["id"]: p for p in named if any(m == "exclude" for m, _ in conc.get(p["id"], []))}
    noted = [p for p in named if p["id"] not in excluded and any(m == "note" for m, _ in conc.get(p["id"], []))]
    if not excluded and not noted:
        return reply, set()

    def reason_of(product_id: str, mode: str) -> str:
        return next(r for m, r in conc[product_id] if m == mode)

    lines = reply.split("\n")
    bullets = [i for i, line in enumerate(lines) if _BULLET_RE.match(line)]
    kept_lines = [
        line for i, line in enumerate(lines)
        if not (i in bullets and any(re.search(rf"\({re.escape(pid)}\)", line) for pid in excluded))
    ]
    removed_any = len(kept_lines) != len(lines)
    remaining_bullets = [line for line in kept_lines if _BULLET_RE.match(line)]
    single_recommendation = not bullets and any(
        lower.startswith(p["name"].lower()) for p in excluded.values()
    )

    if excluded and ((bullets and not remaining_bullets) or single_recommendation):
        first = next(iter(excluded.values()))
        text = (
            f"I can't recommend {first['name']} for you: {reason_of(first['id'], 'exclude')}. "
            "Please check with a doctor or pharmacist first — I'm happy to look at other options."
        )
        return text, set(excluded)

    out = "\n".join(kept_lines) if removed_any else reply
    notices = [
        f"- {p['name']}: {reason_of(p['id'], 'exclude')}"
        for p in excluded.values()
    ]
    if notices:
        heading = "Left out because of what you told me:" if removed_any else "Please be careful with:"
        out = f"{out.rstrip()}\n\n{heading}\n" + "\n".join(notices)
        if not removed_any:
            out += "\nI'd suggest not choosing it without checking with a doctor or pharmacist."
    for p in noted:
        out += f"\n\nNote on {p['name']}: {reason_of(p['id'], 'note')}."
    return out, set(excluded)
