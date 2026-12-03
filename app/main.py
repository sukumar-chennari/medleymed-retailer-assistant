import json
import logging
import re
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles

from app import age_hints, brands, comparison, contraindications, guardrails, hinglish, interactions, red_flags, spellfix, store, tools
from app.agent import (
    ORDER_INTENT_RE,
    _has_cancel_intent,
    _has_reorder_intent,
    _has_unnegated_intent,
    _names_a_drug,
    is_info_question,
    resolve_clarification,
    run_turn,
)
from app.schemas import ChatRequest, ChatResponse, FeedbackRequest

logger = logging.getLogger("medicine_assistant")

app = FastAPI()

GENERIC_FAILURE_REPLY = (
    "Sorry, I ran into a problem processing that. Please try again — if it "
    "keeps happening, check that Ollama is running."
)

# The domain is dot-separated labels that each END in a word character. Real
# bug: the old tail `[\w.-]+` also matched trailing punctuation, so
# "my email is bob@gmail.com." captured "bob@gmail.com." — a trailing-dot
# address saved as the customer's email and used as the confirmation
# recipient, which a mail server rejects.
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]*\w)+")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/api/dashboard")
def dashboard():
    user = store.get_user("demo_user")
    orders = store.list_orders("demo_user")
    return {
        "name": user["name"],
        "email": user["email"],
        "address": user["address"],
        "orders": orders,
        "catalog_count": len(store.get_catalog()),
    }


@app.get("/api/metrics")
def metrics():
    return store.get_metrics_summary()


@app.post("/api/feedback")
def feedback(req: FeedbackRequest):
    if req.rating not in ("up", "down"):
        raise HTTPException(status_code=400, detail="rating must be 'up' or 'down'")
    store.log_metric_event(req.session_id, "feedback", req.rating, detail=req.reply_snippet[:200] or None)
    return {"ok": True}


@app.get("/api/catalog")
def catalog():
    return store.get_catalog()


@app.post("/api/reset-demo")
def reset_demo():
    """Wipes orders, session state, and metrics, and resets the saved
    address/email — lets a live demo be re-run from a clean slate without
    restarting the server or touching the database file by hand."""
    store.reset_demo_data()
    return {"ok": True}


def _extract_email(text: str) -> tuple[str | None, str]:
    """Pulls an email address out of free text if present, e.g. a user typing
    their address and email in the same message. Returns (email_or_None,
    remaining_text_with_email_removed)."""
    match = EMAIL_RE.search(text)
    if not match:
        return None, text
    email = match.group(0)
    # Drop the words that introduced the email ("my email is", "and email me at",
    # "send the confirmation to") with it: "5 Mid Rd, Pune, my email is a@b.com"
    # was saved — and printed on the receipt — as "5 Mid Rd, Pune, my email is"
    # (found Nov 6).
    lead_in_removed = _EMAIL_LEAD_IN_RE.sub("", text[: match.start()])
    remainder = lead_in_removed + text[match.end() :]
    # Also drop a leading label word like "email:" or "mail" that introduced
    # the address, so it doesn't linger in the saved shipping address.
    remainder = re.sub(r"[,;:\-\s]*\b(e-?mail|mail)\b\s*:?\s*$", "", remainder, flags=re.IGNORECASE)
    # Punctuation around the email is left behind: sentence punctuation
    # ("...bob@gmail.com.") now that the pattern no longer swallows it, and
    # the wrapper in "(bob@gmail.com)", "<bob@gmail.com>" or a quoted one,
    # which already left "()"/"<>" behind. Without stripping it a bare email
    # isn't recognized as bare (see _is_bare_email) and the stray
    # punctuation is saved as the shipping address.
    remainder = remainder.strip(" ,;:-.!?()<>[]\"'")
    return email, remainder


def _distinct_emails(text: str) -> list[str]:
    """Every different email address in the text, in the order typed."""
    seen: dict[str, str] = {}
    for match in EMAIL_RE.finditer(text):
        address = match.group(0).rstrip(".")
        seen.setdefault(address.lower(), address)
    return list(seen.values())


def _which_email_reply(emails: list[str]) -> str:
    listed = ", ".join(emails[:-1]) + f" and {emails[-1]}"
    return f"I see more than one email address ({listed}) — which one should I use? Please send just that one."


def _looks_like_an_email(text: str) -> bool:
    return EMAIL_RE.search(text) is not None


def _is_bare_email(text: str) -> bool:
    """True when the text is (almost) entirely just an email address, with
    no actual address content alongside it — e.g. answering "what's your
    shipping address?" with only an email. Real bug this guards against:
    _extract_email would strip the email and leave nothing behind, so
    _complete_pending_order's `address_only or address_text` fallback used
    to re-add the raw text — email included — back in as the "address",
    saving and later shipping to the email itself."""
    if not _looks_like_an_email(text):
        return False
    _, remainder = _extract_email(text)
    return not remainder.strip()


# The words that introduce an address: "ship it to", "deliver to:", "my address is",
# "address:". Found Nov 10: only "ship/send/deliver ... to " was stripped, so
# "Deliver to: 12 Baker Street" was saved (and printed on the receipt) as
# "Shipping to: Deliver to: 12 Baker Street", and "my address is 12 Baker Street"
# was not recognised as an address at all.
_ADDRESS_LEAD_IN = (
    r"(?:actually\s+)?(?:please\s+)?"
    r"(?:(?:ship|send|deliver)\s+(?:it\s+|this\s+|that\s+|them\s+)?to"
    r"|(?:use|put)(?=\s+\d)"
    r"|(?:my|the|our)\s+(?:(?:new|home|shipping|delivery|current)\s+)?address\s+(?:is|would\s+be|will\s+be)"
    r"|(?:(?:shipping|delivery|new|home)\s+)?address\s*:)"
)
ADDRESS_FILLER_RE = re.compile(r"^\s*" + _ADDRESS_LEAD_IN + r"[\s:,\-]+", re.IGNORECASE)
# "...London please" / "...thanks": politeness after the address is not part of it.
_ADDRESS_TRAILER_RE = re.compile(r"[\s,.!;]+(?:(?:instead|now|then|today)[\s,.!;]+)*(?:please|pls|plz|thanks|thank\s+you|thx|ty)?[\s.!]*$", re.IGNORECASE)
_ADDRESS_TRAILING_WORD_RE = re.compile(r"[\s,.!;]+(?:instead|now|then|today|please|pls|plz|thanks|thank\s+you|thx|ty)(?:[\s,.!;]+(?:instead|now|then|today|please|pls|plz|thanks|thank\s+you|thx|ty))*[\s.!]*$", re.IGNORECASE)


# The "no, ..." / "actually ..." that starts an answer to "ship to this address, or a
# different one?": "no, send it to 5 Oak Lane, Leeds" was saved, and printed on the
# receipt, as "Shipping to: no, send it to 5 Oak Lane, Leeds" (found Nov 15). "no" only
# counts when a comma or a ship/send verb follows, so "No. 5 Oak St" keeps its "No.".
_ADDRESS_ANSWER_WORDS_RE = re.compile(
    r"^\s*(?:(?:actually|instead)[\s,.!]+"
    # a street can be called "Well Street" or "Yes Lane": these only count with punctuation
    r"|(?:nope|nah|well|ok|okay|yes|yeah|sure)\s*[,.!]\s*"
    r"|no\s*,\s*|(?:no|nope|nah)\s+(?=(?:please\s+)?(?:ship|send|deliver)\b)"
    # "yes, but send it to X" / "yes ship it to X" / "ok but use X": an agreement followed by the change
    # (found Dec 1: the WHOLE sentence was saved and shipped to as the address)
    r"|(?:yes|yeah|yep|yup|ok|okay|sure|alright|fine)\s*,?\s+(?:but\s+|and\s+)?(?=(?:please\s+)?(?:ship|send|deliver|use|put)\b)"
    r"|(?:yes|yeah|yep|yup|ok|okay|sure|alright|fine)\s*,?\s+but\s*,?\s+|but\s*,?\s+(?=(?:ship|send|deliver|use|put)\b|\d))+",
    re.IGNORECASE,
)


def _strip_address_filler(text: str) -> str:
    """Naturally answering "should I ship to X, or give a different one?"
    tends to produce phrasing like "actually ship to 456 New Ave" rather
    than just the bare address — without this, that whole phrase gets saved
    and shown back verbatim in the order confirmation."""
    text = _ADDRESS_ANSWER_WORDS_RE.sub("", text)
    text = ADDRESS_FILLER_RE.sub("", text)
    text = _ADDRESS_ANSWER_WORDS_RE.sub("", text)
    return _ADDRESS_TRAILING_WORD_RE.sub("", text).strip()


_ADDRESS_FILLER_ONLY_RE = re.compile(r"^\s*" + _ADDRESS_LEAD_IN + r"[\s:,\-]*$", re.IGNORECASE)


def _is_filler_only(text: str) -> bool:
    """True when the text is ONLY the filler phrase ADDRESS_FILLER_RE
    exists to strip, with nothing substantive after it — e.g. a message
    cut short mid-composition. Real bug this guards against:
    _looks_like_a_first_time_address's generic fallback (no digit
    required) accepted bare filler phrases like "ship to" or "please ship
    it to" as a real address, since ADDRESS_FILLER_RE's own \\s+ after
    "to" never matches with nothing following — _strip_address_filler
    left the literal filler phrase intact, and it got saved and shown
    back as the shipping address verbatim."""
    return bool(_ADDRESS_FILLER_ONLY_RE.match(text))


_DRUG_WITH_STRENGTH_RE = re.compile(r"^[a-z]+ \d+\s?mg\b")


def _names_a_catalog_product(text: str) -> bool:
    """True when the text contains a catalog product's name, or its drug name
    with the strength ("ibuprofen 200mg"). Such text is a product reference,
    never a shipping address — but the name's digits ("200mg") and length
    used to be enough for _looks_like_an_address to accept it, so a pending
    order took "I'd like to order Ibuprofen 200mg Tablets" as the address
    and shipped the FIRST product to that sentence."""
    normalized = " ".join(text.lower().replace("\u2019", "'").split())
    for product in store.get_catalog():
        name = product["name"].lower()
        if name in normalized:
            return True
        short = _DRUG_WITH_STRENGTH_RE.match(name)
        if short and short.group(0) in normalized:
            return True
    return False


# Instructions and changes of mind are never an address. Found Oct 23: with an
# order awaiting its address, "make it 2" passed the digit-and-length test and
# was saved as the shipping address — the order was placed to "make it 2", and
# every later order asked the customer to confirm that text. The generic
# fallback for a bare place name is equally permissive, so anything made only
# of conversational words and small numbers is refused as well.
_INSTRUCTION_START_RE = re.compile(
    r"^\s*(?:(?:oh|well|so|um|uh|hmm|sorry)[\s,.!]+)*"
    r"(?:make\s+(?:it|that|this)|change\s+(?:it|that|this|the\s+(?:order|quantity))|actually\b|wait\b|instead\b|"
    r"never\s*mind|forget\s+(?:it|that)|i\s+(?:want|would|need|meant|changed|think|said)\b|i'd\b|let'?s\b|"
    r"can\s+you\b|could\s+you\b|no\s+wait\b|just\s+(?:\d|one|two|three|a\b)|"
    r"(?:show|tell|list|give|compare|explain|display)\s+(?:me|us)\b)",
    re.IGNORECASE,
)
_CONVERSATIONAL_WORDS = {
    "make", "it", "that", "this", "just", "only", "actually", "i", "want", "no", "wait", "instead", "please", "x",
    "of", "the", "same", "more", "another", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "twice", "double", "units", "unit", "boxes", "box", "packs", "pack", "tablets", "tablet", "them", "those",
    "quantity", "qty", "to", "a", "an", "and", "or", "yes", "yeah", "ok", "okay", "sure", "thanks", "thank", "you",
    "changed", "mind", "my", "me", "give", "lets", "let", "s", "do", "is", "be", "so", "then", "also", "too", "much",
    # Pleasantries and fillers. A stateful fuzz found "hmm" and "later" saved as
    # the shipping address (and an order placed to them) when an order waited for
    # its address: the bare-place-name fallback accepted any short word (Nov 2).
    "hmm", "hmmm", "hm", "umm", "um", "uh", "well", "hello", "hi", "hey", "k", "kk", "fine", "cool", "great", "nothing",
    "idk", "dunno", "stop", "bye", "goodbye", "what", "huh", "oh", "ah", "wow", "lol", "haha", "pls", "plz", "good", "nice",
    "alright", "right", "never", "cancel", "skip", "later", "now", "not", "hold", "on", "ty", "thankyou", "thanku", "maybe",
    "perhaps", "sorry", "oops", "why", "how", "who", "when", "where", "which", "nope", "nah",
    # Answers to the clarifying questions and order commands typed while an order
    # waits for its address. A fuzz invariant ("the saved address must be one the
    # customer actually gave") found orders shipped to "adult", "dry" and "order it"
    # (Nov 5).
    "dry", "wet", "chesty", "productive", "child", "children", "kid", "kids", "baby", "infant", "toddler", "adult", "myself",
    "grown", "order", "buy", "purchase", "place", "add", "cart", "basket", "again", "first", "second", "third", "fourth",
    "fifth", "last", "both", "all", "each", "every", "other", "either", "neither", "any", "some", "same",
}


# "order ibuprofen 400mg" (a strength we don't stock) names no catalog product,
# so the product-name check let it through as an address: with an order waiting
# it was saved as the shipping address and the waiting order was placed to it.
# A sentence that starts like an order AND names a drug is an order, not an
# address ("Order Street 5, Mumbai" names no drug and still passes).
_STARTS_LIKE_AN_ORDER_RE = re.compile(
    r"^\s*(?:(?:please|actually|no|wait|ok|okay)[\s,.!]+)*(?:order|buy|get\s+me|give\s+me|send\s+me|i\s+(?:want|need)|i'd\s+like|switch\s+to)\b",
    re.IGNORECASE,
)


# "I have a stomach ulcer", "I'm pregnant", "my son is allergic": a statement about
# the customer is not an address, however short (the stateful fuzz saw one saved
# as the shipping address and the order placed to it, Nov 3).
_SELF_STATEMENT_START_RE = re.compile(
    r"^\s*(?:i\s*(?:'m|am|have|had|feel|think|need|can'?t|cannot|don'?t|do\s+not|was|got|get|will|would|should|want|wish|take|took)\b"
    r"|i've\b|im\s+(?:a|an|the|not|so|very|sick|ill|allergic|pregnant|on|taking|having|feeling)\b"
    r"|my\s+(?:\w+\s+){1,5}?(?:has|have|had|is|was|hurts|feels)\b|(?:it|he|she|they)\s*(?:'s|is|has|was)\b)",
    re.IGNORECASE,
)


# Words that make a number-less text a sentence rather than a place name. The fuzz
# kept finding new ones one at a time ("send me the receipt", "for myself", "show
# me all your products"), so this is a broad set of everyday verbs, pronouns,
# prepositions and request words. "of", "the" and "and" are deliberately NOT here:
# real names contain them ("Bay of Bengal", "The Mall").
_NON_PLACE_WORDS = {
    "send", "show", "tell", "give", "get", "take", "make", "need", "want", "have", "has", "had", "do", "does", "did", "can",
    "could", "will", "would", "should", "may", "might", "must", "go", "come", "see", "look", "know", "think", "say", "ask",
    "use", "find", "put", "keep", "let", "help", "call", "try", "work", "feel", "leave", "bring", "start", "end", "check",
    "you", "your", "yours", "he", "she", "they", "we", "us", "our", "his", "her", "their", "its", "me", "my", "mine", "myself",
    "for", "with", "from", "about", "into", "over", "after", "before", "between", "under", "off", "out", "up", "down", "if",
    "than", "because", "this", "that", "these", "those", "there", "here", "what", "which", "who", "whom", "whose", "when",
    "where", "why", "how", "is", "are", "was", "were", "be", "been", "am", "not", "no", "yes", "please", "thanks", "thank",
    "receipt", "order", "orders", "product", "products", "medicine", "medicines", "address", "email", "mail", "name", "thing",
    "things", "same", "more", "again", "one", "ones", "also", "just", "only", "very", "much", "many", "some", "any", "all",
    "compare", "explain", "list", "display", "them", "it", "him",
}


# A number followed by a unit of time, dose, money or age is a quantity, not a house
# number: "for 3 days", "5 years old", "650 mg tablets", "every 6 hours", "20
# dollars". A stateful probe found all of them accepted as the shipping address
# (Nov 10). Single letters (c, f, g), "old" and "times" are NOT units here:
# "12 C Block", "12 Old Kent Road" and "7 Times Square" are addresses.
_NUMBER_WITH_UNIT_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:st|nd|rd|th)?\s*(?:days?|weeks?|hours?|hrs?|months?|years?|yrs?|minutes?|mins?|mg|ml|mcg|"
    r"tablets?|tabs?|pills?|capsules?|doses?|am|pm|dollars?|rupees?|rs|usd|inr|percent|degrees?)\b"
    # ...unless a street word follows: "22 MG Road", "10 Hours Lane", "5 Tab Marg"
    r"(?!\s+(?:road|rd|street|st|lane|ln|avenue|ave|marg|nagar|colony|square|sq|circle|cross|main|park|market|layout|"
    r"enclave|plaza|way|drive|dr|boulevard|blvd|place|pl|court|ct|garden|gardens|path|chowk|bazaar|highway|hwy)\b)"
    r"|\d\s*%",
    re.IGNORECASE,
)


def _only_quantities_no_house_number(text: str) -> bool:
    """True when every number in the text sits in front of a unit word."""
    if not _NUMBER_WITH_UNIT_RE.search(text):
        return False
    return not re.search(r"\d", _NUMBER_WITH_UNIT_RE.sub(" ", text))


def _is_not_an_address_phrase(text: str) -> bool:
    if _INSTRUCTION_START_RE.match(text) or _SELF_STATEMENT_START_RE.match(text):
        return True
    if _only_quantities_no_house_number(text):
        return True
    if not any(ch.isdigit() for ch in text) and (set(re.findall(r"[^\W\d_]+", text.lower())) & _NON_PLACE_WORDS):
        return True
    # Commands and greetings are not addresses either: the fuzz saw orders shipped
    # to "reorder that" and "good morning" (Nov 5).
    # (Only without a house number: "reorder that" has none, while "123 Cancel
    # Reorder Rd" is an address.)
    if not any(ch.isdigit() for ch in text) and (
        _has_reorder_intent(text) or _has_cancel_intent(text) or guardrails.deterministic_pleasantry_reply(text)
    ):
        return True
    # While an order waits for its address the spelling / language normalisers are
    # skipped (an address must be stored exactly as typed), which left this check
    # blind to "ordr ibuprofin 200 mg" and a romanised Telugu symptom sentence. So
    # look at the NORMALISED text here, without changing what is stored.
    fixed = spellfix.correct(text)
    if fixed != text and (
        _STARTS_LIKE_AN_ORDER_RE.match(fixed) and (_names_a_drug(fixed) or _STRENGTH_RE.search(fixed))
    ):
        return True
    if hinglish.gloss(text) != text and not any(ch.isdigit() for ch in text):
        return True   # a symptom sentence in another language ("12 Khansi Road, ..." has a number and passes)
    if _STARTS_LIKE_AN_ORDER_RE.match(text) and (_names_a_drug(text) or _STRENGTH_RE.search(text)):
        return True
    # Unicode-aware on purpose: with [a-z] only, a Telugu or Devanagari address
    # such as "7 బాగ్ లింగంపల్లి, హైదరాబాద్" reduced to the single token "7" and
    # was refused as "just a small number" (found Oct 29).
    tokens = re.findall(r"\d+|[^\W\d_]+", text.lower().replace("'", " "))
    if not tokens:
        return True   # no letters or digits at all ("...", "?!", "💊"): not an address
    return all(t in _CONVERSATIONAL_WORDS or (t.isdigit() and len(t) <= 2) for t in tokens)


def _looks_like_an_address(text: str) -> bool:
    """A pending order treats the user's next message as their shipping address —
    but only if it plausibly is one. Without this, a reply like "thank you" or
    "actually never mind" gets silently saved and used as the shipping address.
    Also rejects anything containing a product id pattern (fev-001, col-002) —
    a message like "order col-001" has a digit and is long enough to pass the
    basic check, but is clearly a product reference, not an address."""
    text = _strip_address_filler(text)
    if guardrails.PRODUCT_ID_RE.search(text):
        return False
    if _names_a_catalog_product(text) or _names_an_order_id(text) or _is_not_an_address_phrase(text):
        return False
    if _is_bare_email(text):
        return False
    return any(ch.isdigit() for ch in text) and len(text) >= 8


# A bare place name ("hyderabad") is a completely normal way to answer a
# fresh "what's your address?" ask, but has no digit — without this, it
# fell through to the general LLM turn, which is exactly what let the model
# claim "I've saved your address" ungrounded (see
# guardrails.claims_address_saved for the actual safety net this depends on
# regardless). Deliberately scoped to ONLY the pending_product_id
# first-time-address context (see chat()) rather than folded into
# _looks_like_an_address itself — the pending_address_confirmation context
# has a real third option ("sure, whatever you think is best" meaning
# "just use what's on file") that this heuristic would wrongly capture as
# a brand new address if applied there too.
_QUESTION_WORDS = {
    "who", "what", "when", "where", "why", "how", "is", "are", "can",
    "could", "would", "will", "do", "does", "did", "should",
}


def _looks_like_a_first_time_address(text: str) -> bool:
    if _is_filler_only(text):
        return False
    text = _strip_address_filler(text)   # "my address is Hyderabad" -> "Hyderabad"
    if _looks_like_an_address(text):
        return True
    if guardrails.PRODUCT_ID_RE.search(text):
        return False
    if _names_a_catalog_product(text) or _names_an_order_id(text) or _is_not_an_address_phrase(text):
        return False
    if _is_bare_email(text):
        return False
    if _is_filler_only(text):
        return False
    stripped = text.strip()
    if not (2 <= len(stripped) <= 80):
        return False
    if "?" in stripped:
        return False
    first_word = re.split(r"[\s,]+", stripped.lower(), maxsplit=1)[0]
    if first_word in _QUESTION_WORDS:
        return False
    if _declines(stripped):
        return False
    if tools.classify(stripped) is not None:
        return False
    return True


def _refusal_at_completion(session_id: str, product_id: str) -> str | None:
    """A condition stated AFTER an order was started must still stop it. Found by
    the stateful fuzz (Nov 3): "order Ibuprofen 200mg Tablets" ... "I have a
    stomach ulcer" ... then the address -> the ibuprofen order was placed.
    start_order only checks at the moment it begins; this checks again when the
    order is completed, with the whole conversation including the current
    message."""
    product = store.find_product(product_id)
    if product is None:
        return None
    history = [
        m["content"] for m in store.get_session_messages(session_id)
        if m.get("role") == "user" and isinstance(m.get("content"), str)
    ]
    return contraindications.refusal_for(product, contraindications.stated_text(history))


def _complete_pending_order(session_id: str, pending: dict, address_text: str) -> str:
    """Deterministically finishes an order once the user's next message supplies
    the address, instead of trusting the LLM to chain save_address + place_order
    + send_confirmation_email itself across turns (see agent.py/tools.py for why)."""
    refusal = _refusal_at_completion(session_id, pending["product_id"])
    if refusal:
        store.clear_pending_order(session_id)
        store.clear_pending_address_confirmation(session_id)
        return f"Sorry, {refusal}"
    email_in_text, address_only = _extract_email(address_text)
    store.save_address("demo_user", _strip_address_filler(address_only or address_text))
    if email_in_text:
        store.save_email("demo_user", email_in_text)

    order = json.loads(tools.place_order(pending["product_id"], pending.get("quantity", 1)))
    if "error" in order:
        return f"Sorry, something went wrong placing that order: {order['error']}"

    recipient_email = store.get_email("demo_user")
    summary = (
        f"Order {order['order_id']}: {order['quantity']}x {order['product_name']} "
        f"(${order['total_price_usd']}) to {order['address']}"
    )

    if recipient_email:
        email_result = json.loads(tools.send_confirmation_email(recipient_email, summary))
        order["email_sent"] = email_result.get("sent", False)
    else:
        # No email on file at all — the order still ships fine (address is
        # all that requires), but ask for an email so a confirmation can go
        # out; the next message is captured as the email, same pattern as
        # the address flow above.
        store.set_pending_email(session_id, order["order_id"])
        order["email_sent"] = False

    return guardrails.build_order_confirmation(order)


def _complete_confirmed_order(session_id: str, pending: dict) -> str:
    """Finishes an order once the user has confirmed the address already on
    file is still correct, rather than assuming it silently — real orders
    always ship somewhere real; a stale saved address is a genuine mistake
    worth double-checking, not just a demo nicety."""
    refusal = _refusal_at_completion(session_id, pending["product_id"])
    if refusal:
        store.clear_pending_order(session_id)
        store.clear_pending_address_confirmation(session_id)
        return f"Sorry, {refusal}"
    order = json.loads(tools.complete_confirmed_order(session_id, pending["product_id"], pending.get("quantity", 1)))
    if "error" in order:
        return f"Sorry, something went wrong placing that order: {order['error']}"
    return guardrails.build_order_confirmation(order)


# Filler words stripped before checking for an ordinal/positional selection
# phrase — "last item bro" and "the second one please" both need to reduce
# to just the meaningful word(s) before matching.
_SELECTION_FILLER_WORDS = {
    "bro", "please", "pls", "the", "that", "item", "items", "option",
    "options", "product", "products", "number", "no",
}
_ORDINAL_TO_INDEX = {
    "first": 1, "1st": 1,
    "second": 2, "2nd": 2,
    "third": 3, "3rd": 3,
    "fourth": 4, "4th": 4,
    "fifth": 5, "5th": 5,
}


def _resolve_bare_selection(text: str, last_products: list[dict] | None) -> dict | None:
    """After a product list is shown, users very naturally reply with just a
    number ("3"), an ordinal phrase ("last one", "the third item bro"), or an
    id fragment ("001") rather than the full product_id — and the model
    handles bare numbers fine but ordinal phrases unreliably (observed: asked
    "last one" after a fever list, it fabricated an entirely unrelated cold
    product list instead of picking the actual last fever item — presumably
    a hallucinated fresh lookup_symptom call with nothing grounding it).
    Resolving these deterministically against whatever list was actually
    just shown removes that failure mode the same way bare digits already
    are handled — matching by the product id's numeric suffix first for
    plain digits (unambiguous even though ids like fev-001/col-001 collide
    numerically across categories, since we only ever look inside the
    specific list just shown), falling back to plain list position; ordinal
    phrases resolve to list position directly, since "last"/"third" refer to
    what was actually displayed, not a catalog id."""
    if not last_products:
        return None
    t = text.strip().lower().strip("!.,? ")

    if re.fullmatch(r"\d{1,3}", t):
        n = int(t)
        for product in last_products:
            suffix = product["id"].split("-")[-1]
            if suffix.isdigit() and int(suffix) == n:
                return product
        if 1 <= n <= len(last_products):
            return last_products[n - 1]
        return None

    words = [w for w in re.findall(r"[a-z0-9]+", t) if w not in _SELECTION_FILLER_WORDS]
    if not words:
        return None

    # "one" doubles as a generic filler noun when paired with an ordinal
    # word ("second one", "last one") but means position 1 on its own
    # ("one" / "just one").
    if len(words) > 1 and "one" in words and (words[0] == "last" or words[0] in _ORDINAL_TO_INDEX):
        words = [w for w in words if w != "one"]

    def _at(n: int) -> dict | None:
        return last_products[n - 1] if 1 <= n <= len(last_products) else None

    if words == ["last"]:
        return last_products[-1]
    if words == ["one"]:
        return _at(1)
    if len(words) == 1 and words[0] in _ORDINAL_TO_INDEX:
        return _at(_ORDINAL_TO_INDEX[words[0]])
    return None


# Every word a purely-affirmative reply could plausibly be built from.
# "yes please" broke the old exact-phrase-list version of this check (it
# wasn't one of the enumerated phrases, so it fell through to the LLM, which
# then called start_order with a product *name* instead of its id and
# produced a confused "I made an error" reply). Checking that EVERY word in
# the message belongs to this set (rather than ANY word) fixes that without
# reopening the exact risk the original design avoided: a message like "ok
# but what about the ibuprofen instead" has words ("but", "ibuprofen",
# "instead") outside this set, so it still correctly fails the check.
AFFIRMATIVE_WORDS = {
    "yes", "yeah", "yep", "yup", "sure", "ok", "okay", "please", "confirm",
    "go", "ahead", "do", "it", "place", "order", "the", "sounds", "good",
    "great", "perfect", "thats", "works", "lets",
    # Casual variants observed in real testing — "ok continue bro" fell
    # through to the generic re-ask because "continue" and "bro" weren't
    # recognized, producing a stuck loop even though the intent was clearly
    # to proceed.
    "continue", "proceed", "bro", "dude", "man", "correct", "right", "fine",
    "cool", "alright",
    # Found Dec 1: "go for it", "absolutely", "of course", "definitely", "confirmed", "y" got the generic
    # re-ask (or the model) when "ship to the address on file?" was open. Only unambiguous confirmation
    # words are added here; the rest ("ship it", "same address", "use that address", "that one") are PHRASES
    # below, because loose words such as "thanks", "one" or "that" must NOT make "thank you" or a bare "one"
    # a yes.
    "y", "absolutely", "definitely", "confirmed", "agreed", "affirmative", "yessir", "bilkul",
    # romanised Hindi / Telugu (best-effort; needs a native speaker's review)
    "haan", "han", "ji", "theek", "thik", "sahi", "avunu", "sare", "sari",
}
_AFFIRMATIVE_PHRASES = {
    "why not", "go for it", "of course", "i confirm", "ship it", "ship there", "ship it there", "ship to that address",
    "use that address", "use that one", "use the same address", "use the same", "use it", "same address", "same one", "same",
    "that one", "the same", "the same one", "that address", "the same address", "that is right", "that is correct", "thats right",
    "thats correct", "sounds right", "send it", "send it there", "yes ship it", "go with that",
    "theek hai", "thik hai", "sahi hai", "haan theek hai", "haan sahi hai",
}
_PLAIN_FILLERS = {"yes", "yeah", "yep", "yup", "ok", "okay", "sure", "please", "alright", "fine", "cool", "bro", "dude", "man"}


def _is_affirmative(text: str) -> bool:
    """A bare "yes"/"ok"/"yes please" is the natural way to respond to
    "would you like to order this?"."""
    normalized = text.strip().lower().strip("!.,? ")
    words = re.findall(r"[a-z']+", normalized)
    if not words:
        return False
    if all(w in AFFIRMATIVE_WORDS for w in words) or " ".join(words) in _AFFIRMATIVE_PHRASES:
        return True
    # a phrase, with plain "yes / ok / sure / please" around it: "ok ship it", "sure, why not", "yes use that address"
    start, end = 0, len(words)
    while start < end and words[start] in _PLAIN_FILLERS:
        start += 1
    while end > start and words[end - 1] in _PLAIN_FILLERS:
        end -= 1
    return " ".join(words[start:end]) in _AFFIRMATIVE_PHRASES


# Signals like "no new one" / "i'll give another address" / "different one"
# reject the address on file but don't yet supply a replacement — distinct
# from genuine ambiguity. Observed failure: several such phrasings in a row
# ("no new one", "i will give another address", "i will give different
# one") all hit the same unhelpful "should I ship to X, or give a different
# address?" re-ask verbatim, producing a real stuck loop with no progress.
ADDRESS_REJECTION_WORDS = {"no", "not", "different", "another", "new", "change", "elsewhere", "else", "other", "wrong", "incorrect", "outdated"}
# "old" alone is far too common ("my 5 year old"): only the phrase counts
_OLD_ADDRESS_RE = re.compile(r"\bold\s+address\b|\bprevious\s+address\b", re.IGNORECASE)
# Real bug: 6 was picked by only checking the shortest known-good
# phrasings in tests/test_main_heuristics.py, without also checking
# conversation_eval.py's own established "no, i will give a different
# one" (7 words) — which this cap then silently broke, regressing a
# previously-passing scripted conversation. 8 covers that phrase with a
# little headroom while still well under the 9-word false-positive case
# ("actually, do you have any other cold medicine options") this cap
# exists to reject.
MAX_ADDRESS_REJECTION_WORDS = 8


def _wants_different_address(text: str) -> bool:
    # Real bug: unlike _declines below (which has this same cap for the
    # same reason), this had no length limit at all — several of
    # ADDRESS_REJECTION_WORDS ("no", "new", "other"...) are common enough
    # that an unrelated, longer message asking a real question ("do you
    # have any other cold medicine options") got misread as rejecting the
    # address on file, derailing the conversation into "what's the new
    # shipping address?" instead of ever answering the actual question.
    words = re.findall(r"[a-z']+", text.lower())
    if not words or len(words) > MAX_ADDRESS_REJECTION_WORDS:
        return False
    return any(w in ADDRESS_REJECTION_WORDS for w in words) or bool(_OLD_ADDRESS_RE.search(text))


# Short + contains a clear decline word — same conservative pattern as
# guardrails.py's GREETING_WORDS/BYE_WORDS (a short message containing one
# of these is basically never anything else). Used to detect the user
# opting out of a pending email/address ask rather than answering it.
DECLINE_WORDS = {
    "no", "nope", "nah", "skip", "cancel", "nevermind", "later",
    # romanised Hindi / Telugu "no" (found Dec 3: "nahi chahiye" went to the model; best-effort, needs a native
    # speaker's review)
    "nahi", "nahin", "nhi", "vaddu", "kaadu",
}
MAX_DECLINE_WORDS = 6


# Two-word and idiomatic ways of backing out. Only "nevermind" (one word) was known:
# "never mind", "stop" and "forget it" with an order waiting for its address went to
# the model, the order stayed pending, and the next address-like message shipped it
# (found Nov 14). Deliberately NOT "don't want": "I don't want that address" rejects
# the address, not the order.
_DECLINE_PHRASE_RE = re.compile(
    r"\brehne\s+do\b|\bmat\s+(?:bhejo|karo|karna|bhejna)\b|\b(?:zaroorat|jarurat|zarurat)\s+nahi\b|\bbad\s+mein\b|\bbaad\s+mein\b|"
    r"\bnot\s+now\b|\bnever\s*mind\b|\bforget\s+(?:it|that|this)\b|\bstop\b|\bleave\s+it\b|\bdrop\s+it\b|"
    r"\b(?:i\s+)?changed\s+my\s+mind\b|\bnot\s+interested\b|\bno\s+thanks?\b",
    re.IGNORECASE,
)


def _declines(text: str) -> bool:
    words = re.findall(r"[a-z']+", text.lower())
    if not words or len(words) > MAX_DECLINE_WORDS:
        return False
    return (
        any(w in DECLINE_WORDS for w in words)
        or bool(_DECLINE_PHRASE_RE.search(text))
    )


def _looks_like_order_cancellation(text: str) -> bool:
    """"cancel" is in DECLINE_WORDS because "cancel that"/"cancel" alone is a
    natural way to opt out of a pending email/address ask — but "cancel my
    order" right after an order was just placed (pending_email_order_id
    context) is almost never that; it's a request to actually cancel the
    real order, which needs the agent's real cancel_order tool. Found via
    conversation_eval.py: "please cancel my order" was silently swallowed
    as "no, skip the confirmation email" and the order was never touched."""
    words = set(re.findall(r"[a-z']+", text.lower()))
    return "cancel" in words and ("order" in words or _names_an_order_id(text))


_ORDER_ID_IN_TEXT_RE = re.compile(r"\bord-\d+\b", re.IGNORECASE)


def _names_an_order_id(text: str) -> bool:
    """A message naming a specific order ("cancel ord-0002 please") is about
    that order, never an answer to a pending email/address question. Real
    bug: with an email prompt outstanding, that message matched the decline
    words ("cancel") and got "the order's already confirmed without an email
    receipt" — the order was not cancelled and the customer was told it was
    fine. The same words are consumed by the two address-pending decline
    branches, which also told the customer nothing was placed."""
    return bool(_ORDER_ID_IN_TEXT_RE.search(text))


# A plain "reorder that" must be handled in code, not left to the model.
# Real bug, seen in 3 of ~8 live conversation_eval.py runs: the model skipped
# its reorder_last tool call and either invented a receipt for an order that
# never existed (now caught by the "order id:" guard) or fell back to a
# generic reply — so no address confirmation was ever set up, and the next
# message ("no, I'll give a different one") fell through to the model too.
# Same "don't trust the model with a state change" treatment as a bare
# "yes" or a numbered selection. Deliberately only the PLAIN request: any
# quantity ("2 of them", "another", "twice"), product id, email, or a long
# message is left to the model, which can use reorder_last's quantity
# argument.
_QUANTITY_WORDS_RE = re.compile(
    r"\b(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|twice|double|couple|pair|another|more|extra)\b",
    re.IGNORECASE,
)
MAX_REORDER_REQUEST_WORDS = 8


def _is_plain_reorder_request(text: str) -> bool:
    words = re.findall(r"[a-z']+", text.lower())
    if not words or len(words) > MAX_REORDER_REQUEST_WORDS:
        return False
    if "@" in text or guardrails.PRODUCT_ID_RE.search(text) or _QUANTITY_WORDS_RE.search(text):
        return False
    # A question that merely contains the phrase ("what is the same as before in
    # ibuprofen") is not a request to reorder (Nov 11).
    if words[0] in {"what", "whats", "what's", "why", "how", "which", "who", "when", "where", "is", "are", "does"}:
        return False
    return _has_reorder_intent(text)


# A message that clearly orders ONE specific catalog product by name — which is
# exactly what the dashboard's "Ask Assistant" button sends ("I'd like to
# order <product name>") — must start that order, not be put through the
# symptom-clarification machinery. Real bug, found by sending that button's
# text for all 10 catalog products through the real route: 0 of 10 started an
# order. Most got "Is this fever for a child, or for an adult/yourself?" —
# including "Children's Paracetamol Syrup" — and "Cough Suppressant Syrup"
# got "is your cough dry or wet?"; after answering, the customer was told the
# product they had already named "would be a good fit" and STILL hadn't been
# asked for an address; and the model told one customer it "couldn't find
# Guaifenesin Expectorant Syrup in our catalog". Handled in code, like a bare
# numbered selection and a plain "reorder that". Only the clear case:
# unnegated order intent, exactly one product named (by full name or id), not
# an information question, and at most one unambiguous quantity cue once the
# name is removed (the names themselves contain numbers like "500mg") —
# anything else is left to the model. A quantity ("order 2 Ibuprofen 200mg
# Tablets", "... twice") was first left to the model too, and it re-asked the
# age question or invented a product ("Col-004, which is a fever medicine"):
# 0 of 5 phrasings reached a pending order.
_MAX_NAMED_ORDER_WORDS = 14

# Quantity cues a named order may carry. "another/more/extra" are NOT here:
# they depend on what was ordered before, so the model gets those.
_NUMBER_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "twice": 2, "double": 2,
    "couple": 2, "pair": 2, "dozen": 12,
}
_QUANTITY_TOKEN_RE = re.compile(r"\b(?:\d+|" + "|".join(_NUMBER_WORDS) + r")\b")
_AMBIGUOUS_QUANTITY_RE = re.compile(r"\b(?:another|more|extra)\b")


def _parse_quantity(rest: str) -> int | None:
    """The one explicit quantity in `rest` (the message with the product name
    removed), 1 when there is none, None when it is ambiguous (two cues, or
    "another"/"more"/"extra"). Out-of-range values are returned as-is:
    tools.start_order clamps them and says so."""
    if _AMBIGUOUS_QUANTITY_RE.search(rest):
        return None
    # "5 year old" / "6 months old" / "I'm 30" is who the medicine is for, not how
    # many to order ("order ibuprofen for my 5 year old" ordered 5, capped to 2;
    # found Nov 12).
    rest = age_hints.strip_ages(rest)
    # "-1" is not "1": 0 is reported by start_order as "wasn't valid, used 1"
    # instead of quietly ordering one as if that was what was asked.
    if re.search(r"(?:^|\s)-\d", rest):
        return 0
    # "a dozen" is 12 (then capped and said so), "half a dozen" is 6.
    rest = re.sub(r"\bhalf\s+(?:a\s+)?dozen\b", "six", rest)
    rest = re.sub(r"\b(?:\d+|two|three|four|five|six|ten)\s+dozen\b", "12", rest)  # far over the limit either way
    tokens = _QUANTITY_TOKEN_RE.findall(re.sub(r"\bx(\d+)\b", r"\1", rest))
    if not tokens:
        return 1
    if len(tokens) > 1:
        return None
    token = tokens[0]
    return int(token) if token.isdigit() else _NUMBER_WORDS[token]


# Verbs that order a product without saying "order": found Oct 23 — with an
# order waiting, "actually give me paracetamol 500mg instead" got the
# child-or-adult question and left the old order pending. Needs both these
# verbs and partial names ("paracetamol 500mg", a unique ingredient).
_NAMED_ORDER_VERB_RE = re.compile(
    r"\b(?:give\s+me|send\s+me|i\s+want|i\s+need|i'd\s+like|i\s+would\s+like|switch\s+to|change\s+to|swap\s+to|"
    r"go\s+(?:with|for)|let'?s\s+(?:do|go\s+with)|instead)\b",
    re.IGNORECASE,
)
# "I want to KNOW about ibuprofen" is not an order.
_NOT_AN_ORDER_RE = re.compile(
    r"\b(?:know|learn|ask|asking|wonder|understand|find\s+out|whether|about|if|how|why|safe|safely|dosage|dose|side\s*effects?|"
    r"price|cost|availab\w*|stock|compare|difference)\b",
    re.IGNORECASE,
)
_STRENGTH_RE = re.compile(r"\b\d+\s?mg\b", re.IGNORECASE)
_NAME_WITH_STRENGTH_RE = re.compile(r"^([a-z]+)(?:\s+extra\s+strength)?\s+(\d+mg)\b")


def _product_aliases(product: dict, catalog: list[dict]) -> list[str]:
    """Ways a customer names a product: the full name, "paracetamol 500mg", and
    an active-ingredient word that belongs to this product alone ("ibuprofen" —
    but not "paracetamol", which several products contain)."""
    aliases = [product["name"].lower()]
    strength = _NAME_WITH_STRENGTH_RE.match(aliases[0])
    if strength:
        aliases.append(f"{strength.group(1)} {strength.group(2)}")
        # "paracetamol 650" (no unit) names the same product (found Nov 14).
        aliases.append(f"{strength.group(1)} {strength.group(2).removesuffix('mg')}")
        if "extra strength" in aliases[0]:
            aliases += [f"{strength.group(1)} extra strength", f"extra strength {strength.group(1)}"]
    if "&" in product["name"]:
        # "Cold & Flu Multi-Symptom Relief" / "Children's Cold & Cough Syrup": the explicit forms only.
        # A bare "cold and flu" is also the CATEGORY ("something for cold and flu"), so it is not an alias.
        plain = re.sub(r"\s+(?:multi[- ]symptom|relief|tablets|syrup)\b.*$", "", product["name"].lower())   # "cold & flu"
        aliases += [plain, plain.replace("&", "and") + " relief", plain.replace("&", "and") + " multi-symptom", plain.replace("&", "and") + " multi symptom"]
        aliases += [plain.replace("&", "and") + " syrup"] if "syrup" in product["name"].lower() else []
    for word in re.findall(r"[a-z]+", product["active_ingredient"].lower()):
        if len(word) >= 5 and sum(1 for p in catalog if word in p["active_ingredient"].lower()) == 1:
            aliases.append(word)
    return sorted(set(aliases), key=len, reverse=True)


# "order" as a NOUN: "my ibuprofen order", "check my ibuprofen order", "status of the ibuprofen order",
# "ibuprofen order status", "track my cetirizine order". All of these STARTED A NEW ORDER for the product named
# (11 of 17 lookup phrasings, found Nov 30): the word "order" matched as if it were the verb.
_ORDER_AS_NOUN_RE = re.compile(
    # at least ONE word between the determiner and "order": "my ibuprofen order", "the last order". Without
    # it ("place my order for ibuprofen", "add ibuprofen to my order", "my order is ibuprofen") the order is
    # being CREATED, and must still be.
    r"\b(?:my|the|your|this|that|previous|last|latest|recent|first|second|third|old|past|earlier)\s+(?:[\w'&-]+\s+){1,3}orders?\b"
    r"|\borders?\s+(?:status|history|details?|number|id|confirmation|summary|tracking|total|date|list)\b"
    r"|\b(?:show|list|view|see|check|find|track|status|details?|history|look\s+up|lookup)\b.{0,30}\borders?\b",
    re.IGNORECASE,
)


def _order_is_a_noun(text: str) -> bool:
    return bool(_ORDER_AS_NOUN_RE.search(text))


_EXCLUDING_BEFORE_RE = re.compile(
    r"\b(?:instead\s+of|other\s+than|rather\s+than|apart\s+from|anything\s+but|everything\s+but|but\s+not|except(?:\s+for)?|besides|"
    r"excluding|not|without|avoid(?:ing)?|no)\s+(?:the\s+|any\s+|some\s+|a\s+)?$",
    re.IGNORECASE,
)


def _resolve_named_product_order(text: str) -> tuple[dict, int] | None:
    words = re.findall(r"[a-z']+", text.lower())
    if not words or len(words) > _MAX_NAMED_ORDER_WORDS or "@" in text:
        return None
    if _order_is_a_noun(text):
        return None
    # "... ship to 9 Oak Ave": the 9 belongs to an address, not a quantity (the
    # complete version of this message is handled by _parse_compound_order).
    if _SHIP_TO_RE.search(text) or _BARE_TO_ADDRESS_RE.search(text):
        return None
    if words[0] in _QUESTION_WORDS or is_info_question(text):
        return None
    ordering = _has_unnegated_intent(text, ORDER_INTENT_RE)
    gives = _has_unnegated_intent(text, _NAMED_ORDER_VERB_RE) and not _NOT_AN_ORDER_RE.search(text)
    if not (ordering or gives):
        return None

    normalized = " ".join(text.lower().replace("\u2019", "'").split())
    catalog = store.get_catalog()
    named = {}
    for product in catalog:
        for alias in _product_aliases(product, catalog):
            found = re.search(rf"(?<![a-z]){re.escape(alias)}(?![a-z])", normalized)
            # "recommend something INSTEAD OF ibuprofen", "I want something OTHER THAN ibuprofen", "anything
            # BUT ibuprofen": the product named is the one to AVOID, and it started an order for it (found Dec 1)
            if found and _EXCLUDING_BEFORE_RE.search(normalized[max(0, found.start() - 24): found.start()]):
                continue
            if found:
                named[product["id"]] = (product, alias)
                break
    for product_id in {m.lower() for m in guardrails.PRODUCT_ID_RE.findall(text)}:
        product = store.find_product(product_id)
        if product:
            named.setdefault(product["id"], (product, product_id))
    if len(named) != 1:
        return None
    product, matched = next(iter(named.values()))

    rest = normalized.replace(matched, " ")
    if "extra strength" in product["name"].lower():
        rest = rest.replace("extra strength", " ")   # a name, not the "extra" quantity cue
    # A strength left over after the name ("ibuprofen 400mg") is a different
    # product than the one we matched.
    if _STRENGTH_RE.search(rest):
        return None
    quantity = _parse_quantity(rest)
    if quantity is None:
        return None
    return product, quantity


# Two or more products in one message: "order ibuprofen and cetirizine", "I want 2 ibuprofen and 1
# cetirizine". The shop holds one pending order at a time. What happened was arbitrary: some phrasings
# went to the model, and "give me ibuprofen and the cold & flu" silently ordered only the ibuprofen and
# never mentioned the other (found Nov 28). The first product is started and the rest are named, plainly.
_MULTI_SPLIT_RE = re.compile(r"\s*(?:,|&|\+|\band\b|\bplus\b|\bthen\b|\balso\b)\s*", re.IGNORECASE)


def _multi_product_order(text: str) -> list[tuple[dict, int]] | None:
    words = re.findall(r"[a-z']+", text.lower())
    if not words or len(words) > 26 or "@" in text or "?" in text or words[0] in _QUESTION_WORDS or is_info_question(text):
        return None
    if _order_is_a_noun(text):
        return None
    if not (_has_unnegated_intent(text, ORDER_INTENT_RE) or _has_unnegated_intent(text, _NAMED_ORDER_VERB_RE)):
        return None
    found: list[tuple[dict, int]] = []
    # "cold & flu" is ONE product's name: keep its ampersand out of the split
    protected = text
    for product in store.get_catalog():
        for first, second in re.findall(r"(\w+)\s*&\s*(\w+)", product["name"]):
            protected = re.sub(rf"\b({first})\s*&\s*({second})\b", "\\1 \u0001 \\2", protected, flags=re.IGNORECASE)
    for segment in _MULTI_SPLIT_RE.split(protected):
        segment = segment.replace(" \u0001 ", " & ")
        if not segment.strip():
            continue
        resolved = _resolve_named_product_order("order " + segment.strip())
        if resolved and resolved[0]["id"] not in {p["id"] for p, _ in found}:
            found.append(resolved)
    return found if len(found) >= 2 else None


def _reply_for_multi_product_order(session_id: str, products: list[tuple[dict, int]]) -> str:
    (first, quantity), rest = products[0], products[1:]
    order = json.loads(tools.start_order(first["id"], session_id, quantity))
    reply = _reply_for_start_order_result(order)
    names = " and ".join(p["name"] for p, _ in rest)
    if "error" in order:
        return f"{reply}\n\nYou also asked for {names}. I can place one product per order, so if you still want it, just ask me to order {names}."
    return (
        f"{reply}\n\nI can place one product per order, so I've started {first['name']}. "
        f"When that is done, just ask me to order {names} next."
    )


# Reordering a SPECIFIC past order. "reorder my paracetamol" and "order the same ibuprofen again" started an
# order for the MOST RECENT order's product (the cetirizine), ignoring the product named: the wrong medicine
# (found Nov 28). "reorder ord-0002", "the first one" and "same as my second order" went to the model. The
# order is picked by its id, its position or its product, over ALL past orders (a cancelled one can be
# reordered); with the same product and quantity it had.
_REORDER_SELECTOR_INTENT_RE = re.compile(r"\b(?:re-?order|repeat|redo|same\s+as|order\s+the\s+same)\b", re.IGNORECASE)


def _specific_reorder(text: str) -> tuple[dict | None, str | None]:
    """(order to repeat, None) | (None, a message) | (None, None) when no particular order is meant."""
    words = re.findall(r"[a-z']+", text.lower())
    if not words or len(words) > 14 or "@" in text or "?" in text or words[0] in _QUESTION_WORDS:
        return None, None
    if not _REORDER_SELECTOR_INTENT_RE.search(text) or _has_cancel_intent(text) or _CANCEL_EXCEPTION_RE.search(text):
        return None, None
    orders = sorted(store.list_orders("demo_user"), key=lambda o: int(o["order_id"].split("-")[-1]))
    if not orders:
        return None, None
    ids: list[str] = []
    for match in re.finditer(r"\bord-?\s*(\d{1,4})\b|\border\s*(?:number|no\.?|num)\s*#?\s*(\d{1,4})\b", text, re.IGNORECASE):
        ids.append(f"ord-{int(match.group(1) or match.group(2)):04d}")
    if ids:
        found = next((o for o in orders if o["order_id"] == ids[0]), None)
        return (found, None) if found else (None, f"I couldn't find an order with the ID {ids[0]}.")
    ordinal = _ORDINAL_RE.search(text)
    if ordinal:
        position = _ORDINAL_WORDS.get((ordinal.group(1) or "").lower()) or int(ordinal.group(2))
        if 1 <= position <= len(orders):
            return orders[position - 1], None
        return None, f"You only have {len(orders)} past order{'s' if len(orders) != 1 else ''}, so there is no number {position}."
    named = _orders_naming_a_product(text, orders)
    products = {o["product_id"] for o in named}
    if len(products) == 1:
        return max(named, key=lambda o: int(o["order_id"].split("-")[-1])), None
    return None, None


def _reply_for_specific_reorder(session_id: str, order: dict, text: str = "") -> str:
    quantity = order.get("quantity", 1)
    # an explicit number in the message wins over the old quantity ("reorder 1 of the ibuprofen"); the id and
    # the position ("ord-0002", "number 2", "the 2nd one") are not quantities, and neither is a bare "one"
    stripped = re.sub(r"\bord-?\s*\d+\b|\border\s*(?:number|no\.?|num)?\s*#?\s*\d+\b|#\s*\d+|\b\d+(?:st|nd|rd|th)\b", " ", text, flags=re.IGNORECASE)
    explicit = re.search(r"\b(\d{1,2})\b|\b(two|three|four|five)\b", stripped, re.IGNORECASE)
    if explicit:
        quantity = int(explicit.group(1)) if explicit.group(1) else _NUMBER_WORDS[explicit.group(2).lower()]
    started = json.loads(tools.start_order(order["product_id"], session_id, quantity))
    shown = started.get("quantity", quantity) if "error" not in started else quantity
    return f"Reordering {order['order_id']} ({shown} x {order['product_name']}).\n\n{_reply_for_start_order_result(started)}"


# Changing an order that is ALREADY PLACED ("change my order to 2", "update ord-0002 quantity to 2", "add
# another ibuprofen to my last order", "swap my paracetamol for ibuprofen"). Nothing in the shop edits a
# placed order. These went to the model (which could say "updated!") or, once order lookups were answered in
# code, just showed the order with no word that it had NOT changed (found Nov 30). The honest answer, naming
# the order and the way to get what they want.
_MODIFY_VERB_RE = re.compile(
    r"\b(?:change|update|edit|modify|amend|swap|replace|switch|increase|decrease|reduce|adjust|alter|add|make|set|instead)\b", re.IGNORECASE
)
_ORDER_SELECTOR_RE = re.compile(r"\bord-?\d+\b|\b(?:my|the)\s+(?:[\w'&-]+\s+){0,2}orders?\b|\border\s*(?:number|no\.?)?\s*#?\s*\d+\b", re.IGNORECASE)


def _order_modification_reply(text: str) -> str | None:
    words = re.findall(r"[a-z']+", text.lower())
    if not words or len(words) > 18 or "@" in text or "?" in text and words[0] in _QUESTION_WORDS and words[0] not in {"can", "could"}:
        return None
    if not _MODIFY_VERB_RE.search(text) or not _ORDER_SELECTOR_RE.search(text):
        return None
    if _is_order_address_change(text) or _has_cancel_intent(text) or _has_reorder_intent(text) or _REORDER_SELECTOR_INTENT_RE.search(text):
        return None
    # "add ibuprofen to my order" while ordering is how an order is built, not a change to a placed one
    if re.search(r"\b(?:add|put)\b.{0,30}\b(?:to|in|into)\s+my\s+order\b", text, re.IGNORECASE) and not re.search(r"\bord-?\d+\b|\b(?:last|previous|latest)\b", text, re.IGNORECASE):
        return None
    orders = sorted(store.list_orders("demo_user"), key=lambda o: int(o["order_id"].split("-")[-1]))
    if not orders:
        return "You don't have any orders to change yet."
    active = [o for o in orders if o["status"] != "cancelled"]
    target = None
    for match in re.finditer(r"\bord-?\s*(\d{1,4})\b|\border\s*(?:number|no\.?)?\s*#?\s*(\d{1,4})\b", text, re.IGNORECASE):
        target_id = f"ord-{int(match.group(1) or match.group(2)):04d}"
        target = next((o for o in orders if o["order_id"] == target_id), None)
        if target is None:
            return f"I couldn't find an order with the ID {target_id}."
        break
    if target is None:
        named = _orders_naming_a_product(text, active)
        target = named[-1] if named else (active[-1] if active else orders[-1])
    if target["status"] == "cancelled":
        return f"Order {target['order_id']} is already cancelled, so there is nothing to change. If you want it again, say \"reorder {target['order_id']}\"."
    return (
        f"I can't change an order that's already placed ({target['order_id']}: {target['quantity']} x {target['product_name']}). "
        f'If you want a different quantity or product, I can cancel it (say "cancel {target["order_id"]}") and you can place a new order.'
    )


# Questions about the customer's orders, answered from the real order rows: a particular order ("status of
# ord-2", "is ord-0002 cancelled", "the ibuprofen order"), a list ("show my cancelled orders", "order
# history"), a count ("how many orders have I placed") and a total ("how much did I spend"). They went to the
# model, which has to be trusted to call the lookup tool and to repeat the numbers right (found Nov 30);
# every figure here is computed, so none can be invented.
_ORDER_WORD_RE = re.compile(r"\borders?\b|\bord-?\d+\b|\bpurchases?\b", re.IGNORECASE)
# "how many orders have I placed" is about the customer's orders; "how many can I order" is the limit
_HOW_MANY_RE = re.compile(
    r"\bhow\s+many\s+orders?\s+(?:have\s+i|did\s+i|do\s+i\s+have|i\s+have|i'?ve|are\s+there|in\s+total|so\s+far)\b", re.IGNORECASE
)
# questions ABOUT ordering in general, which have their own answers (the limit, the policy) or the model
_GENERAL_ORDER_QUESTION_RE = re.compile(
    r"\b(?:max(?:imum)?|min(?:imum)?|limit)\b.{0,25}\borders?\b|\borders?\b.{0,25}\b(?:max(?:imum)?|min(?:imum)?|limit|quantity|process|policy|tracking|minimum)\b"
    r"|\b(?:can|could|may|should)\s+(?:i|we|you)\b.{0,30}\border\b|\bhow\s+(?:do|to|can)\s+(?:i\s+)?(?:place|make|put|do)\b"
    r"|\bwhat\s+(?:is|are|'s)\s+(?:an?|the)\s+orders?\b|\bdo\s+you\s+(?:have|offer|do|support)\b|\borders?\s+(?:are\s+)?possible\b"
    r"|\bhow\s+(?:many|much|long)\b(?!.{0,20}\b(?:orders?\s+(?:have|did|do)\s+i|i\s+(?:spend|spent|pay|paid)))",
    re.IGNORECASE,
)
_SPEND_RE = re.compile(r"\bhow\s+much\s+(?:did|have|do)\s+i\s+(?:spend|spent|pay|paid)\b|\b(?:total|amount)\s+(?:i\s+)?(?:spent|spend|paid)\b|\bhow\s+much\s+have\s+i\s+spent\b", re.IGNORECASE)
_STATUS_FILTER_CANCELLED_RE = re.compile(r"\bcancell?ed\b", re.IGNORECASE)
_STATUS_FILTER_ACTIVE_RE = re.compile(r"\b(?:active|open|current|pending|placed|live)\b", re.IGNORECASE)
_FIRST_LAST_RE = re.compile(
    r"\b(?:(?P<last>last|latest|most\s+recent|previous|newest|final)|(?P<first>first|earliest|oldest))\s+(?:one|order|purchase)\b"
    r"|\bwhat\s+(?:did|have)\s+i\s+order(?:ed)?\s+(?:(?P<last2>last|most\s+recently)|(?P<first2>first))\b",
    re.IGNORECASE,
)


def _order_lookup_reply(text: str, shown_products: list[dict] | None = None) -> str | None:
    # "order number 3" right after a product list is picking the third product, not looking up order 3
    pick = _BARE_ORDER_NUMBER_RE.match(text)
    if pick and shown_products and 1 <= int(pick.group(1)) <= len(shown_products):
        return None
    words = re.findall(r"[a-z']+", text.lower())
    if not words or len(words) > 16 or "@" in text or "?" in text and len(words) > 14:
        return None
    if _has_cancel_intent(text) or _REORDER_SELECTOR_INTENT_RE.search(text) or _has_reorder_intent(text):
        return None
    if _MODIFY_VERB_RE.search(text) and _ORDER_SELECTOR_RE.search(text):
        return None
    # other handlers own these (found by the existing tests when this one was added): a receipt request
    # ("resend my order confirmation"), a delivery / tracking / refund policy question ("track my order"),
    # changing the address of a placed order, and the saved email / address queries
    if _is_receipt_request(text) or _policy_reply(text) or _is_order_address_change(text) or _is_email_query(text) or _is_address_query(text):
        return None
    spend = bool(_SPEND_RE.search(text))
    if _GENERAL_ORDER_QUESTION_RE.search(text) and not spend and not _HOW_MANY_RE.search(text) and not re.search(r"\bord-?\d+\b", text, re.IGNORECASE):
        return None
    if not (_ORDER_WORD_RE.search(text) or spend):
        return None
    what_did_i_order = bool(re.search(r"\bwhat\s+(?:did|have)\s+i\s+order(?:ed)?\b", text, re.IGNORECASE))
    has_id = bool(re.search(r"\bord-?\d+\b", text, re.IGNORECASE))
    if not (spend or what_did_i_order or has_id or _order_is_a_noun(text) or _HOW_MANY_RE.search(text) or re.search(r"\b(?:is|was|did|are|do|have|what|which)\b", text, re.IGNORECASE)
            or re.fullmatch(r"(?:my\s+)?orders?", text.strip(" ?!.").lower())):
        return None
    if not (what_did_i_order or has_id) and _has_unnegated_intent(re.sub(_ORDER_AS_NOUN_RE, " ", text), ORDER_INTENT_RE) and not _HOW_MANY_RE.search(text) and not spend:
        # "order" still a VERB once the noun uses are removed ("I want to order ibuprofen")
        return None
    orders = sorted(store.list_orders("demo_user"), key=lambda o: int(o["order_id"].split("-")[-1]))
    if not orders:
        return "You haven't placed any orders yet."
    active = [o for o in orders if o["status"] != "cancelled"]

    if spend:
        total = round(sum(o.get("total_price_usd", 0) for o in active), 2)
        cancelled = len(orders) - len(active)
        extra = f" ({cancelled} cancelled order{'s are' if cancelled != 1 else ' is'} not counted)" if cancelled else ""
        return f"Your {len(active)} active order{'s' if len(active) != 1 else ''} add up to ${total:.2f}{extra}."
    if _HOW_MANY_RE.search(text) and not re.search(r"\bord-?\d+\b", text, re.IGNORECASE):
        cancelled = len(orders) - len(active)
        return f"You have placed {len(orders)} order{'s' if len(orders) != 1 else ''}: {len(active)} active and {cancelled} cancelled."

    chosen = None
    ids: list[str] = []
    for match in re.finditer(r"\bord-?\s*(\d{1,4})\b|\border\s*(?:number|no\.?|num)\s*#?\s*(\d{1,4})\b", text, re.IGNORECASE):
        ids.append(f"ord-{int(match.group(1) or match.group(2)):04d}")
    ids = list(dict.fromkeys(ids))
    if ids:
        chosen = [o for o in orders if o["order_id"] in ids]
        if not chosen:
            return f"I couldn't find an order with the ID {ids[0]}."
    else:
        ordinal = _ORDINAL_RE.search(text)
        first_last = _FIRST_LAST_RE.search(text)
        if ordinal:
            position = _ORDINAL_WORDS.get((ordinal.group(1) or "").lower()) or int(ordinal.group(2))
            if not 1 <= position <= len(orders):
                return f"You only have {len(orders)} order{'s' if len(orders) != 1 else ''}, so there is no number {position}."
            chosen = [orders[position - 1]]
        elif first_last:
            chosen = [orders[-1]] if (first_last.group("last") or first_last.group("last2")) else [orders[0]]
        else:
            named = _orders_naming_a_product(text, orders)
            if named:
                chosen = named
    if chosen is None:
        chosen = orders
        if _STATUS_FILTER_CANCELLED_RE.search(text):
            chosen = [o for o in orders if o["status"] == "cancelled"]
            if not chosen:
                return "You don't have any cancelled orders."
        elif _STATUS_FILTER_ACTIVE_RE.search(text):
            chosen = active
            if not chosen:
                return "You don't have any active orders."
    return guardrails.build_order_status_report(chosen)


# "Change my shipping address to X" and "what address do you have on file?"
# have no tool-backed path that works with the small local model. Real bug,
# found by a live probe: the model called save_address, then wrote "Order
# updated! ... Shipping to: X" for orders it never touched, the
# unverified-completion guard replaced that with its generic "what symptom
# is this for (fever or cold)?" — and the plain question "what address do you
# have on file for me?" got the same non-answer. Both are handled in code.
# Saying plainly that already-placed orders keep their address matters: there
# is no tool that edits an order, and the model's invented "updated" receipts
# claimed otherwise.
_ADDRESS_CHANGE_RE = re.compile(
    r"^\s*(?:please\s+)?(?:(?:can|could|would) you\s+(?:please\s+)?)?"
    r"(?:change|update|set|replace|switch)\s+(?:my|the)\s+"
    r"(?:(?:shipping|delivery|home)\s+)?address\s+(?:to|as)\s+(?P<address>.+?)\s*[.!]?\s*$",
    re.IGNORECASE,
)
_ADDRESS_QUERY_RE = re.compile(
    r"\b(?:my\s+(?:(?:shipping|delivery|saved|home|current)\s+)?address"
    r"|(?:saved|stored)\s+address"
    r"|address\s+(?:do\s+you\s+have|you\s+have|is\s+saved|(?:is\s+)?on\s+file))\b",
    re.IGNORECASE,
)
_ADDRESS_QUERY_STARTS = {"what", "what's", "whats", "which", "show", "tell", "do", "can", "could", "where"}
_MAX_ADDRESS_QUERY_WORDS = 12


# The other ways of handing over an address with no order waiting: "my address is X",
# "new address: X", "ship to X from now on". Only "change/update/set my address to X"
# was handled in code, so these went to the model (found Nov 15).
_ADDRESS_STATEMENT_RES = (
    re.compile(
        r"^\s*(?:please\s+)?(?:my|the|our)\s+(?:(?:new|shipping|delivery|home|current)\s+)*address\s+"
        r"(?:is|will\s+be|would\s+be|should\s+be)\s*:?\s+(?P<address>.+?)\s*$",
        re.IGNORECASE,
    ),
    re.compile(r"^\s*(?:(?:new|shipping|delivery|home)\s+)+address\s*:\s*(?P<address>.+?)\s*$", re.IGNORECASE),
    re.compile(
        r"^\s*(?:please\s+)?(?:ship|send|deliver)\s+(?:(?:everything|it|my\s+orders?|orders?|them)\s+)?to\s+(?P<address>.+?)\s+"
        r"(?:from\s+now\s+on|in\s+(?:the\s+)?future|going\s+forward|from\s+here\s+on|by\s+default)\s*[.!]?\s*$",
        re.IGNORECASE,
    ),
)


# "my address is wrong / old / the same": a comment about the address, not an address.
_NOT_AN_ADDRESS_VALUE_WORDS = {
    "wrong", "incorrect", "correct", "right", "fine", "ok", "okay", "old", "outdated", "new", "same", "different",
    "changed", "missing", "invalid", "saved", "here", "there", "home", "work", "office", "unknown", "private", "secret",
    "updated", "already", "on", "file", "set", "not", "no", "yes", "the", "a", "an", "and", "or", "it", "this", "that",
}


def _extract_address_change(text: str) -> str | None:
    match = _ADDRESS_CHANGE_RE.match(text)
    if not match:
        for pattern in _ADDRESS_STATEMENT_RES:
            match = pattern.match(text)
            if match:
                words = re.findall(r"[a-z']+", match.group("address").lower())
                if not any(ch.isdigit() for ch in match.group("address")) and all(w in _NOT_AN_ADDRESS_VALUE_WORDS for w in words):
                    return None
                break
    if not match:
        return None
    address = _strip_address_filler(match.group("address").strip())
    return address if address and _looks_like_a_first_time_address(address) else None


def _is_address_query(text: str) -> bool:
    words = re.findall(r"[a-z']+", text.lower())
    if not words or len(words) > _MAX_ADDRESS_QUERY_WORDS or "@" in text:
        return False
    if _has_unnegated_intent(text, ORDER_INTENT_RE) or _ADDRESS_CHANGE_RE.match(text):
        return False
    return words[0] in _ADDRESS_QUERY_STARTS and bool(_ADDRESS_QUERY_RE.search(text))


def _reply_for_address_change(address: str) -> str:
    saved = json.loads(tools.save_address(address))
    if not saved.get("saved"):
        return "Sorry, I couldn't save that address — could you send it again?"
    note = ""
    if store.list_orders("demo_user"):
        note = " Orders you've already placed still ship to the address they were placed with."
    return f"Done — I've saved {saved['address']} as your shipping address for future orders.{note}"


def _reply_for_address_query() -> str:
    address = store.get_address("demo_user")
    if not address:
        return "I don't have a shipping address on file for you yet — I'll ask for one when you place an order."
    return f"The shipping address I have on file for you is: {address}"


# Price questions. The catalog has a price for every product and the order
# confirmation shows it, but asking for it first failed: "how much does
# Ibuprofen 200mg Tablets cost?" got "the price is not explicitly stated in
# our knowledge base" (while recommending a dose), "what's the price of
# col-003" got the out-of-scope decline, and "how many tablets..." style
# questions got an age clarification. The knowledge-base documents hold no
# prices — the catalog does — so these are answered from it in code.
_PRICE_RE = re.compile(
    r"\b(?:prices?|pricing|priced|costs?|how much (?:is|are|does|do|would|for)|total\s+(?:cost\s+|price\s+)?(?:for|of))\b", re.IGNORECASE
)
_PRICE_NOT_DOSE_RE = re.compile(r"\b(?:dose|dosage|dosing|take|taking|safe|side\s*effects?)\b", re.IGNORECASE)
_CHEAPEST_RE = re.compile(
    r"\b(?:cheap(?:est)?|lowest[- ]priced?|least expensive|most affordable)\b", re.IGNORECASE
)
_PRICIEST_RE = re.compile(r"\b(?:most\s+expensive|priciest|highest[- ]priced?|costliest|most\s+costly)\b", re.IGNORECASE)
_COLD_CATEGORY_WORDS = {"cold", "cough", "flu", "congestion", "runny", "allergy", "allergies", "hayfever"}
_MAX_PRICE_QUESTION_WORDS = 16


def _products_named_in(text: str) -> list[dict]:
    """Catalog products the text names: by full name or id, otherwise by an
    active-ingredient word ("ibuprofen" -> Ibuprofen 200mg Tablets,
    "paracetamol" -> all three paracetamol products)."""
    normalized = " ".join(text.lower().replace("\u2019", "'").split())
    catalog = store.get_catalog()
    named = [p for p in catalog if p["name"].lower() in normalized]
    ids = {m.lower() for m in guardrails.PRODUCT_ID_RE.findall(text)}
    named += [p for p in catalog if p["id"] in ids and p not in named]
    if named:
        return named
    # "paracetamol 500mg" names ONE product; the ingredient fallback below used to
    # answer with all four paracetamol products (found Nov 11). Two strengths in
    # one message ("500mg and 650mg") still mean "all of them".
    if len(_STRENGTH_RE.findall(normalized)) <= 1:
        by_strength = [
            p for p in catalog
            if any(
                (any(ch.isdigit() for ch in alias) or "extra strength" in alias) and re.search(rf"(?<![a-z]){re.escape(alias)}(?![a-z])", normalized)
                for alias in _product_aliases(p, catalog)
            )
        ]
        if by_strength:
            return by_strength
    tokens = set(re.findall(r"[a-z]+", normalized))
    return [
        p for p in catalog
        if any(len(word) >= 5 and word in tokens for word in re.findall(r"[a-z]+", p["active_ingredient"].lower()))
    ]


_ABOUT_THE_SHOWN_LIST_RE = re.compile(r"\b(?:which\s+(?:one|of)|of\s+(?:these|those|them)|the\s+cheapest\s+one|these|those)\b", re.IGNORECASE)


def _quantity_asked_about(text: str, product: dict, catalog: list[dict]) -> int | None:
    """"how much for 2 ibuprofen" asks for a total, not the unit price (the unit
    price used to be the whole answer, found Nov 11). None when no quantity is
    stated or it is ambiguous."""
    normalized = " ".join(text.lower().replace("\u2019", "'").split())
    for alias in _product_aliases(product, catalog) + [product["id"]]:
        if re.search(rf"(?<![a-z]){re.escape(alias)}(?![a-z])", normalized):
            rest = normalized.replace(alias, " ")
            if _STRENGTH_RE.search(rest):
                return None
            quantity = _parse_quantity(rest)
            return quantity if quantity and quantity > 0 else None
    return None


def _price_reply(text: str, shown_products: list[dict] | None = None) -> str | None:
    words = re.findall(r"[a-z']+", text.lower())
    if not words or len(words) > _MAX_PRICE_QUESTION_WORDS or "@" in text:
        return None
    if _PRICE_NOT_DOSE_RE.search(text):
        return None
    catalog = store.get_catalog()

    # "which one is cheapest" right after a list means THAT list. It used to
    # answer with the cheapest product in the whole catalog (found Oct 28:
    # after a cold list, "Paracetamol 500mg Tablets", which was not on screen).
    if shown_products and len(shown_products) > 1 and _CHEAPEST_RE.search(text) and _ABOUT_THE_SHOWN_LIST_RE.search(text):
        cheapest = min(p["price_usd"] for p in shown_products)
        winners = " and ".join(p["name"] for p in shown_products if p["price_usd"] == cheapest)
        return f"Of the products I just showed you, the lowest-priced is {winners} at ${cheapest:.2f}."

    if shown_products and len(shown_products) > 1 and _PRICIEST_RE.search(text) and (_ABOUT_THE_SHOWN_LIST_RE.search(text) or len(words) <= 6):
        top = max(p["price_usd"] for p in shown_products)
        winners = " and ".join(p["name"] for p in shown_products if p["price_usd"] == top)
        return f"Of the products I just showed you, the highest-priced is {winners} at ${top:.2f}."

    if _PRICIEST_RE.search(text) and _CHEAPEST_RE.search(text):
        # "most expensive and cheapest": answer BOTH (one used to be dropped silently)
        scope = " ".join(w for w in words if w in {"fever", "cold", "cough", "flu"})
        low = _price_reply(f"cheapest {scope}", shown_products)
        high = _price_reply(f"most expensive {scope}", shown_products)
        return f"{low}\n{high}" if low and high else (low or high)

    if _PRICIEST_RE.search(text) and not _CHEAPEST_RE.search(text):
        if set(words) & {"fever"} and not set(words) & _COLD_CATEGORY_WORDS:
            category, label = "fever", "fever "
        elif set(words) & _COLD_CATEGORY_WORDS and "fever" not in words:
            category, label = "cold", "cold "
        else:
            category, label = None, ""
        pool = [p for p in catalog if category is None or p["category"] == category]
        top = max(p["price_usd"] for p in pool)
        listed = " and ".join(p["name"] for p in pool if p["price_usd"] == top)
        return f"The highest-priced {label}product we carry is {listed} at ${top:.2f}."

    if _CHEAPEST_RE.search(text):
        if set(words) & {"fever"} and not set(words) & _COLD_CATEGORY_WORDS:
            category, label = "fever", "fever "
        elif set(words) & _COLD_CATEGORY_WORDS and "fever" not in words:
            category, label = "cold", "cold "
        else:
            category, label = None, ""
        pool = [p for p in catalog if category is None or p["category"] == category]
        cheapest = min(p["price_usd"] for p in pool)
        winners = [p for p in pool if p["price_usd"] == cheapest]
        listed = " and ".join(f"{p['name']}" for p in winners)
        return f"The lowest-priced {label}product we carry is {listed} at ${cheapest:.2f}."

    if not _PRICE_RE.search(text):
        return None
    named = _products_named_in(text)
    if not named:
        return None
    if len(named) == 1:
        asked_strengths = {m.replace(" ", "").lower() for m in _STRENGTH_RE.findall(text)}
        if asked_strengths and not all(st in named[0]["name"].lower() for st in asked_strengths):
            # "ibuprofen 400mg": we sell 200mg only; quoting its price as the
            # answer would pass one product off as the other (found Nov 11).
            return (
                f"We don't carry that strength. The closest we have is {named[0]['name']}, "
                f"which costs ${named[0]['price_usd']:.2f}."
            )
        quantity = _quantity_asked_about(text, named[0], catalog)
        if quantity and quantity != 1:
            product = named[0]
            limit = tools.MAX_QUANTITY_PER_ORDER
            shown = min(quantity, limit)
            total = product["price_usd"] * shown
            prefix = f"Our per-order limit is {limit}, so the most you can order at once is " if quantity > limit else ""
            return f"{prefix}{shown} × {product['name']} = ${total:.2f} (${product['price_usd']:.2f} each)."
        return f"{named[0]['name']} costs ${named[0]['price_usd']:.2f}."
    return "Here are the prices:\n" + "\n".join(f"- {p['name']} — ${p['price_usd']:.2f}" for p in named)


# Ibuprofen for a child. The ibuprofen text gives an adult dose only, so a question
# about a child gets that said, not a silent switch to another product (found Nov
# 12: "can I give ibuprofen to my 5 year old" got only "Children's Paracetamol Syrup
# would be a good fit") or a made-up paediatric dose from the model.
_IBUPROFEN_WORD_RE = re.compile(r"\b(?:ibuprofen|advil|brufen|nurofen|motrin|fev-003)\b", re.IGNORECASE)
_CHILD_CUE_RE = re.compile(contraindications.CHILD_CUE, re.IGNORECASE)


def _ibuprofen_for_a_child_reply(text: str) -> str | None:
    if not (_IBUPROFEN_WORD_RE.search(text) and _CHILD_CUE_RE.search(text)):
        return None
    if _has_unnegated_intent(text, ORDER_INTENT_RE) or len(re.findall(r"[a-z']+", text.lower())) > 30:
        return None
    reply = (
        "Our product information for Ibuprofen 200mg Tablets gives an adult dose only — it doesn't say whether, "
        "or how much, to give a child, so I can't confirm it is suitable. Please ask a pharmacist or doctor before "
        "giving ibuprofen to a child."
    )
    syrup = next((p for p in store.get_catalog() if p["name"].lower().startswith("children")), None)
    if syrup:
        reply += f" For a child's fever we carry {syrup['name']} ({syrup['id']}) — ask me about it if you'd like."
    return reply + f"\n\n{guardrails.DISCLAIMER}"


# "Show me all your products" / "what do you sell?" got the out-of-scope
# decline ("This demo only handles fever and cold OTC guidance") — a customer
# asking what the shop carries was told the shop can't help. Answered from the
# catalog. Anything that names a symptom ("what do you have for a cold?") goes
# the normal recommendation route instead.
_CATALOG_LISTING_RE = re.compile(
    r"\b(?:(?:all|every|each)\s+(?:of\s+)?(?:your\s+|the\s+)?(?:products?|medicines?|medications?|items?|drugs?)"
    r"|(?:your|the)\s+(?:full\s+)?(?:products?|medicines?|medications?|catalog(?:ue)?|inventory|range|menu)"
    r"|what\s+(?:do|can)\s+you\s+(?:sell|carry|stock|offer)"
    r"|what\s+(?:products?|medicines?|medications?|items?)\s+(?:do\s+you|are\s+(?:there|available))"
    r"|(?:product|medicine)\s+(?:list|catalog(?:ue)?))\b",
    re.IGNORECASE,
)
_CATALOG_LISTING_STARTS = {
    "show", "list", "what", "what's", "whats", "which", "see", "tell", "give", "can", "could", "do", "display",
}
_MAX_CATALOG_LISTING_WORDS = 12


_NOT_A_LISTING_REQUEST_RE = re.compile(
    r"\b(?:return|returns|refund|exchange|cancel|replace|replacement|take|taking|give|giving|dose|dosage|safe|expire\w*|"
    r"pay|deliver\w*|arrive|track\w*)\b",
    re.IGNORECASE,
)


def _catalog_listing_reply(text: str) -> str | None:
    words = re.findall(r"[a-z']+", text.lower())
    if not words or len(words) > _MAX_CATALOG_LISTING_WORDS or "@" in text:
        return None
    if words[0] not in _CATALOG_LISTING_STARTS or not _CATALOG_LISTING_RE.search(text):
        return None
    # "can I return the medicine" matched "the medicine" and listed the catalog
    # (found Oct 27): these verbs mean the customer wants something else.
    if _NOT_A_LISTING_REQUEST_RE.search(text):
        return None
    if tools.classify(text) is not None or _products_named_in(text) or _has_unnegated_intent(text, ORDER_INTENT_RE):
        return None
    lines = ["Here's what we carry:"]
    for category, heading in (("fever", "Fever"), ("cold", "Cold, cough & allergy")):
        lines.append(f"\n{heading}:")
        for product in store.get_catalog():
            if product["category"] == category:
                lines.append(f"- {product['name']} — ${product['price_usd']:.2f}")
    lines.append("\nTell me what you're dealing with and I'll recommend one, or name the one you'd like to order.")
    return "\n".join(lines)


# Email requests outside the "order just placed, want a receipt?" prompt.
# Live probe (Oct 16): "my email is sukumar@example.com" before ordering got a
# greeting and was NOT saved (so the later order said "I don't have an email
# on file"); "what email do you have for me?" got the generic "what symptom is
# this for (fever or cold)?" non-answer; "send me the receipt" just reprinted
# the order. All three are handled in code from the real saved data.
_EMAIL_WORD_RE = re.compile(r"\be-?mail\b", re.IGNORECASE)
_RECEIPT_REQUEST_RE = re.compile(
    r"\b(?:send|email|e-mail|resend|forward|mail)\b.*\b(?:receipt|confirmation|order details|invoice)\b",
    re.IGNORECASE,
)
_EMAIL_QUERY_STARTS = {"what", "what's", "whats", "which", "show", "tell", "do", "can", "could", "where"}
_MAX_EMAIL_REQUEST_WORDS = 14


def _latest_active_order() -> dict | None:
    orders = [o for o in store.list_orders("demo_user") if o["status"] != "cancelled"]
    return max(orders, key=lambda o: o["order_id"]) if orders else None


def _words_ok(text: str) -> bool:
    words = re.findall(r"[a-z']+", text.lower())
    # "order confirmation/details" is the subject of a receipt request, not an
    # intent to order.
    without_subject = re.sub(r"\border\s+(?:confirmation|details|receipt|summary)\b", " ", text, flags=re.IGNORECASE)
    return (
        bool(words)
        and len(words) <= _MAX_EMAIL_REQUEST_WORDS
        and not _has_unnegated_intent(without_subject, ORDER_INTENT_RE)
        and not _has_reorder_intent(text)
        and not _has_cancel_intent(text)
    )


def _email_to_save(text: str) -> str | None:
    """An email the customer is handing over unprompted ("my email is X",
    "use X as my email", "email me the receipt at X")."""
    if not _words_ok(text) or "?" in text:
        return None
    email, _ = _extract_email(text)
    if not email:
        return None
    if _EMAIL_WORD_RE.search(text) or _RECEIPT_REQUEST_RE.search(text):
        return email
    return None


# "delete my address" / "forget my email" / "clear my data": there was no way to remove a
# saved address or email. The replies were a decline ("this demo only handles fever and
# cold"), or for "forget my email", "what symptom is this for?" (found Nov 15). Orders
# already placed are records and are NOT removed — the reply says so.
_REMOVE_VERB_RE = re.compile(r"\b(?:delete|remove|erase|forget|clear|wipe)\b", re.IGNORECASE)
_REMOVE_ADDRESS_RE = re.compile(r"\b(?:shipping\s+|delivery\s+|saved\s+|stored\s+|home\s+)?address(?:es)?\b", re.IGNORECASE)
_REMOVE_EMAIL_RE = re.compile(r"\be-?mail(?:\s+address)?\b", re.IGNORECASE)
_REMOVE_ALL_RE = re.compile(r"\b(?:data|details|information|info|everything|account|profile)\b", re.IGNORECASE)
_DATA_QUERY_RE = re.compile(
    r"\bwhat\s+(?:data|information|info|details)\b.{0,25}\b(?:store|stored|have|keep|hold|saved?)\b.{0,15}\b(?:about|on)\s+me\b",
    re.IGNORECASE,
)


def _data_removal_reply(text: str) -> str | None:
    words = re.findall(r"[a-z']+", text.lower())
    if not words or len(words) > 10 or "?" in text or "@" in text:
        return None
    if not _REMOVE_VERB_RE.search(text) or not re.search(r"\b(?:my|the|our|saved|stored)\b", text, re.IGNORECASE):
        return None
    if _has_cancel_intent(text) or re.search(r"\borders?\b|\bmessages?\b|\bchat\b", text, re.IGNORECASE):
        return None
    wants_email = bool(_REMOVE_EMAIL_RE.search(text))
    # "email address" is the email, not the shipping address
    wants_address = bool(_REMOVE_ADDRESS_RE.search(_REMOVE_EMAIL_RE.sub(" ", text)))
    wants_all = bool(_REMOVE_ALL_RE.search(text)) and not (wants_address or wants_email)
    if not (wants_address or wants_email or wants_all):
        return None
    removed, absent = [], []
    if wants_address or wants_all:
        (removed if store.get_address("demo_user") else absent).append("shipping address")
        store.clear_address("demo_user")
    if wants_email or wants_all:
        (removed if store.get_email("demo_user") else absent).append("email address")
        store.clear_email("demo_user")
    parts = []
    if removed:
        parts.append(f"Done — I've removed your saved {' and '.join(removed)}.")
    if absent:
        parts.append(f"I didn't have a {' or '.join(absent)} saved for you.")
    if store.list_orders("demo_user"):
        parts.append("Orders you've already placed are kept as order records — I can't delete those here.")
    return " ".join(parts)


def _data_query_reply(text: str) -> str | None:
    if not _DATA_QUERY_RE.search(text):
        return None
    address, email = store.get_address("demo_user"), store.get_email("demo_user")
    orders = store.list_orders("demo_user")
    return (
        "Here's what I have saved for you:\n"
        f"- Shipping address: {address or 'none'}\n"
        f"- Email address: {email or 'none'}\n"
        f"- Orders placed: {len(orders)}\n\n"
        'You can ask me to "delete my address" or "delete my email" at any time.'
    )


def _is_email_query(text: str) -> bool:
    words = re.findall(r"[a-z']+", text.lower())
    if not _words_ok(text) or "@" in text or words[0] not in _EMAIL_QUERY_STARTS:
        return False
    return bool(_EMAIL_WORD_RE.search(text)) and bool(
        re.search(r"\b(?:my|saved|stored|on file|you have|do you have)\b", text, re.IGNORECASE)
    )


def _is_receipt_request(text: str) -> bool:
    return _words_ok(text) and "@" not in text and "?" not in text and bool(_RECEIPT_REQUEST_RE.search(text))


def _reply_for_email_save(email: str, text: str) -> str:
    order = _latest_active_order()
    if order and _RECEIPT_REQUEST_RE.search(text):
        return _complete_pending_email(email, order["order_id"])
    store.save_email("demo_user", email)
    return f"Thanks — I've saved {email} as your email address, so I can send your order confirmations there."


def _reply_for_email_query() -> str:
    email = store.get_email("demo_user")
    if not email:
        return "I don't have an email address on file for you yet — you can give me one any time and I'll save it."
    return f"The email address I have on file for you is: {email}"


def _reply_for_receipt_request(session_id: str) -> str:
    order = _latest_active_order()
    if not order:
        return "You don't have any active orders yet, so there's no receipt to send."
    email = store.get_email("demo_user")
    if email:
        return _complete_pending_email(email, order["order_id"])
    store.set_pending_email(session_id, order["order_id"])
    return f"Sure — what email address should I send the confirmation for order {order['order_id']} to?"


_SORE_THROAT_RE = re.compile(r"\bsore\s+throats?\b|\bthroat\s+(?:pain|infection|ache|hurts?)\b|\bstrep\s+throat\b", re.IGNORECASE)
SORE_THROAT_NOTE = (
    "A note on the sore throat: none of our product information mentions throat relief, so these may not ease it. "
    "If it is severe or doesn't improve, please see a doctor or pharmacist."
)


def _screen_recommendation(session_id: str, reply: str, messages: list[dict]) -> str:
    """Applies what the customer has said about themselves to a recommendation
    — their conditions (see contraindications.py) and a high or long-lasting
    fever (red_flags.doctor_note) — and keeps the stored session consistent
    with what was actually shown."""
    user_texts = [m["content"] for m in messages if m.get("role") == "user" and isinstance(m.get("content"), str)]
    stated = contraindications.stated_text(user_texts)

    # A recommendation of a medicine we don't carry is replaced by what we DO
    # carry with the same ingredient (see brands.recommended_off_catalog).
    off_catalog = brands.recommended_off_catalog(reply, stated)
    if off_catalog:
        replacement = _brand_availability_reply(f"do you have {' and '.join(off_catalog)}", session_id)
        if replacement:
            if messages and messages[-1].get("role") == "assistant" and messages[-1].get("content") == reply:
                messages[-1] = {**messages[-1], "content": replacement}
            reply = replacement

    screened, excluded = contraindications.screen_reply(reply, stated, store.get_catalog())

    note = red_flags.doctor_note(stated)
    if note and contraindications.is_recommendation(screened) and note not in screened:
        screened = f"{screened.rstrip()}\n\n{note}"

    # A sore throat is listed as a cold symptom, but no product's information says
    # anything about throat relief: the list (cetirizine for a "runny nose", ...) was
    # shown as if it treated it (found Nov 13).
    recent = "\n".join(user_texts[-3:] + [contraindications.stated_text([]).strip()])
    if (
        _SORE_THROAT_RE.search(recent)
        and contraindications.is_recommendation(screened)
        and SORE_THROAT_NOTE not in screened
    ):
        screened = f"{screened.rstrip()}\n\n{SORE_THROAT_NOTE}"

    if screened == reply:
        return reply
    if messages and messages[-1].get("role") == "assistant" and messages[-1].get("content") == reply:
        messages[-1] = {**messages[-1], "content": screened}
    last_products = store.get_last_products(session_id)
    if last_products and excluded:
        store.set_last_products(session_id, [p for p in last_products if p["id"] not in excluded])
    if excluded and store.get_last_recommended_product(session_id) in excluded:
        store.clear_last_recommended_product(session_id)
    return screened


def _brand_availability_reply(text: str, session_id: str) -> str | None:
    """"Do you have Advil / Tylenol / Crocin?" — see brands.py. A brand whose
    active ingredient we stock gets those products (and they are remembered, so
    a bare "2" picks one); anything else we don't carry gets an honest "we
    don't carry that" plus what we do."""
    found = brands.classify(text)
    if not found:
        return None
    named_brands, others = found
    ingredients = []
    for brand in named_brands:
        ingredient = brands.BRAND_INGREDIENT[brand]
        if ingredient not in ingredients:
            ingredients.append(ingredient)
    products = [
        p for p in store.get_catalog()
        # Single-ingredient products only: a combination product that merely
        # contains paracetamol is not what someone asking for Crocin wants.
        if p["active_ingredient"].lower() in {ing.lower() for ing in ingredients}
    ]
    asked = ", ".join(w.title() if w not in ("ors",) else w.upper() for w in [*named_brands, *others])
    if not products:
        return (
            f"We don't carry {asked}. I can help with the fever and cold medicines we stock — "
            "tell me what you're dealing with, or say \"show me all your products\"."
        )
    store.set_last_products(session_id, products)
    if len(products) == 1:
        # a lone equivalent is "the product just offered": a bare "yes" orders it
        store.set_last_recommended_product(session_id, products[0]["id"])
    lines = []
    for brand in named_brands:
        if brands.is_ingredient_itself(brand):
            lines.append(f"{brand.title()} is another name for {brands.BRAND_INGREDIENT[brand].lower()}, which we carry:")
        else:
            lines.append(
                f"We don't carry {brand.title()}, but its active ingredient is "
                f"{brands.BRAND_INGREDIENT[brand].lower()}, which we do:"
            )
        break
    if len(named_brands) > 1:
        lines = [f"We don't carry {asked}, but we do carry products with the same active ingredient"
                 f" ({', '.join(i.lower() for i in ingredients)}):"]
    if others:
        lines.append(f"(We also don't carry {', '.join(o.title() for o in others)}.)")
    lines.append("")
    for p in products:
        lines.append(f"- {p['name']} ({p['id']}) — ${p['price_usd']:.2f}")
    lines += ["", "Would you like to order one of these?"]
    return "\n".join(lines)


# "make it 2" / "actually just 1" while an order waits for its address or its
# address confirmation changes THAT order's quantity. Found Oct 23: it was taken
# as the shipping address (fixed above), and once that was refused it fell to
# the model, which ignored the pending order ("So you'd like to confirm
# ordering 1 ...") and left the quantity unchanged. Re-using tools.start_order
# keeps the clamp to the per-order limit, the ingredient/condition refusal and
# the pending state all in one place.
_QTY = r"(?P<qty>-\d{1,3}|\d{1,3}|(?:a\s+)?dozen|one|two|three|four|five|six|seven|eight|nine|ten|twice|double)"
_QUANTITY_CHANGE_RE = re.compile(
    r"^\s*(?:(?:actually|no|wait|ok|okay|oh|sorry|hmm)[\s,.!]+)*"
    r"(?:make\s+(?:it|that|this)(?:\s+to)?|change\s+(?:it|that|this|the\s+quantity)\s+to|let'?s\s+do|just|only|"
    r"i\s+(?:want|need|meant|would\s+like)|i'd\s+like|x)\s*(?:be\s+)?"
    + _QTY + r"\b"
    r"(?:\s+(?:of\s+(?:them|those|it)|please|instead|only|units?|boxes|packs|tablets))*[\s.!]*$",
    re.IGNORECASE,
)
# "actually 2" and "2 please": the verb is left out. Needs an answer-word in front or "please"
# behind, so a bare "2" (an address fragment, a menu pick) is not taken as a quantity.
_BARE_QUANTITY_RES = (
    re.compile(r"^\s*(?:(?:actually|no|wait|ok|okay|oh|sorry|hmm)[\s,.!]+)+" + _QTY + r"\b(?:\s+please)?[\s.!]*$", re.IGNORECASE),
    re.compile(r"^\s*" + _QTY + r"\s+(?:please|pls|plz)[\s.!]*$", re.IGNORECASE),
)
# "double it" / "add one more": relative to what is waiting.
_RELATIVE_QUANTITY_RE = re.compile(
    r"^\s*(?:(?:ok(?:ay)?|and|yes|please|actually|sure)[\s,.!]+)*(?:(?P<double>double\s+(?:it|that|this))|"
    r"(?:add\s+|and\s+)?(?:one|1)\s+more(?:\s+(?:one|please))?)[\s.!]*$",
    re.IGNORECASE,
)


def _quantity_change(text: str, current: int | None = None) -> int | None:
    match = _QUANTITY_CHANGE_RE.match(text) or next((m for m in (r.match(text) for r in _BARE_QUANTITY_RES) if m), None)
    if match:
        raw = re.sub(r"^a\s+", "", match.group("qty").lower())
        return int(raw) if re.fullmatch(r"-?\d+", raw) else _NUMBER_WORDS[raw]
    relative = _RELATIVE_QUANTITY_RE.match(text)
    if relative and current:
        return current * 2 if relative.group("double") else current + 1
    return None


def _reply_for_quantity_change(session_id: str, product_id: str, quantity: int) -> str:
    order = json.loads(tools.start_order(product_id, session_id, quantity))
    reply = _reply_for_start_order_result(order)
    if "error" in order:
        return reply
    product = store.find_product(product_id)
    return f"Got it — {order.get('quantity', quantity)} x {product['name']}. {reply}"


# "One more of the same" / "same again" / "another one" after an order. Found
# Oct 23: the plain-reorder branch deliberately skips anything with a quantity
# word, so these reached the model, which asked "what symptom is this for?" and
# then declined the follow-up "yes" as out of scope. The product is the most
# recent order's (tools.reorder_last resolves it from real data); the quantity
# is the one asked for, 1 by default.
_REPEAT_FILLER = r"(?:(?:ok(?:ay)?|and|yes|yeah|please|then|also|actually|sure)[\s,.!]+)*"
_REPEAT_RES = [
    re.compile(
        rf"^\s*{_REPEAT_FILLER}(?P<qty>one|two|1|2)\s+more(?:\s+(?:one|of\s+(?:the\s+)?(?:same|that|those|it)))?"
        r"(?:\s+please)?[\s.!]*$",
        re.IGNORECASE,
    ),
    # Only explicit wording: a bare "another" / "another one" / "same" after a
    # product list means "show me a different one", not "reorder".
    re.compile(
        rf"^\s*{_REPEAT_FILLER}(?:(?:the\s+)?same(?:\s+(?:thing|one|order))?\s+again|again(?:\s+please)?"
        r"|another(?:\s+one)?\s+of\s+(?:the\s+)?(?:same|that|those|it))(?:\s+please)?[\s.!]*$",
        re.IGNORECASE,
    ),
]
_REPEAT_QTY = {"one": 1, "1": 1, "two": 2, "2": 2}


def _repeat_request_quantity(text: str) -> int | None:
    for pattern in _REPEAT_RES:
        match = pattern.match(text)
        if match:
            raw = (match.groupdict().get("qty") or "one").lower()
            return _REPEAT_QTY.get(raw, 1)
    return None


# "place the order" / "confirm" / "go ahead" / "yes please order it" with NOTHING
# waiting (no pending order, no address confirmation, no open question, no
# product just recommended). A bare "yes" / "ok" / "sure" is deliberately NOT
# included: after a dosage answer it usually replies to "anything else?".
# Found Oct 24: these reached the model, which invented a context
# ("I'll need you to confirm your shipping address before we can proceed",
# "start the order process for ...") and tripped a tool-argument validation
# error behind the scenes. There is nothing to confirm, so say that.
_CONFIRM_ACTION_WORDS = {"confirm", "place", "order", "proceed", "ahead", "do", "continue"}
NOTHING_TO_CONFIRM_REPLY = (
    "There's nothing waiting for me to confirm right now. Tell me what you're dealing with (fever or cold), "
    "name the product you'd like to order, or say \"show me all your products\"."
)


# Replies to the "reply with your email address if you'd like a confirmation
# sent" prompt that are not an email address. Found Oct 25: "yes", "sure" and
# "ok send it" got "Thank you! Your address has been saved" (nothing like that
# happened), "later" got "You've saved your address", "don't send" got "Is the
# address still correct?", "not now" got the out-of-scope decline, and "send it
# to my email" got "what symptom is this for?". Handled only when the bot's
# last message really was that prompt, so a "yes" to "anything else?" later on
# is untouched.
_EMAIL_PROMPT_MARKER = "your email address"
_EMAIL_SKIP_RE = re.compile(
    r"\b(?:later|not\s+now|don'?t\s+(?:send|need|want)|do\s+not\s+(?:send|need|want)|no\s+need|nah|maybe\s+later|"
    r"skip|pass|rather\s+not|without|not\s+needed|no\s+receipt|"
    # "I don't have one" / "no email" / "I have no email": found Nov 20 — the first of these went
    # to the model and left the question open
    r"(?:i\s+)?(?:don'?t|do\s+not)\s+have\s+(?:one|any|an?\s+e-?mail|e-?mail)|(?:i\s+)?(?:have\s+)?no\s+e-?mail|"
    r"haven'?t\s+got\s+(?:one|any)|not\s+interested)\b",
    re.IGNORECASE,
)
# "what email?" / "why do you need my email": answered, and the question stays open.
_EMAIL_WHY_RE = re.compile(
    r"\b(?:what|which|why|how\s+come)\b.{0,30}\be-?mail\b|\be-?mail\b.{0,20}\b(?:for|why)\b\s*\??$|"
    r"\bdo\s+you\s+(?:really\s+)?need\s+(?:my|an?|the)\s+e-?mail\b|"
    r"^\s*(?:why|what\s+for|what\s+is\s+(?:it|that)\s+for|why\s+(?:do\s+you\s+need\s+(?:it|that)|is\s+(?:it|that)\s+needed))\s*\??\s*$",
    re.IGNORECASE,
)
_EMAIL_REFERS_TO_SAVED_RE = re.compile(
    r"\b(?:my\s+|the\s+)?(?:saved|same|existing|usual|previous|stored)\s+(?:e-?mail|one|address)\b|"
    r"\b(?:the\s+)?(?:e-?mail|one|address)\s+(?:you\s+(?:already\s+)?have|on\s+file|i\s+gave\s+(?:you\s+)?before)\b|\bsame\s+one\b",
    re.IGNORECASE,
)
_EMAIL_SEND_IT_RE = re.compile(r"\b(?:send|email|mail)\b.{0,25}\b(?:it|that|this|me|my\s+e-?mail|the\s+(?:receipt|confirmation))\b", re.IGNORECASE)


def _last_message_was_the_email_prompt(messages: list[dict]) -> bool:
    if not messages:
        return False
    last = messages[-1]
    return (
        last.get("role") == "assistant"
        and isinstance(last.get("content"), str)
        and _EMAIL_PROMPT_MARKER in last["content"].lower()
    )


def _email_prompt_reply(text: str, session_id: str, order_id: str, messages: list[dict]) -> str | None:
    if not _last_message_was_the_email_prompt(messages) or "@" in text:
        return None
    words = re.findall(r"[a-z']+", text.lower())
    if not words or len(words) > 10:
        return None
    if _EMAIL_SKIP_RE.search(text) and not _EMAIL_SEND_IT_RE.search(text):
        store.clear_pending_email(session_id)
        return "No problem — the order's already confirmed without an email receipt. Anything else I can help with?"
    if _EMAIL_REFERS_TO_SAVED_RE.search(text):
        saved = store.get_email("demo_user")
        if saved:
            store.clear_pending_email(session_id)
            return _complete_pending_email(saved, order_id)
        # "use my saved email" / "the one on file" with nothing saved went to the model (found Dec 3)
        return f"I don't have an email address saved for you yet. What email address should I send the confirmation for order {order_id} to?"
    if _EMAIL_WHY_RE.search(text):
        return (
            f"I'd use it only to send you the confirmation for order {order_id}. It's optional: reply with "
            'your email address, or say "skip" and the order stays confirmed without one.'
        )
    if _is_affirmative(text) or _EMAIL_SEND_IT_RE.search(text):
        email = store.get_email("demo_user")
        if email:
            store.clear_pending_email(session_id)
            return _complete_pending_email(email, order_id)
        return f"Great — what email address should I send the confirmation for order {order_id} to?"
    return None


# Cancellation requests the model gets wrong. Found Oct 27 with two orders on
# file: "cancel my last order" -> "I don't have any information about an order
# with that ID" (no ID was given), "cancel ord-0001 and ord-0002" and "cancel
# all my orders" -> the out-of-scope decline. Handled from the real order rows,
# with the same semantics as before: an explicit request cancels, a negated or
# question-form one does not, and nothing is cancelled unless it was asked for.
_SCOPE_ALL_RE = re.compile(r"\b(?:all|every|each|both|everything)\b", re.IGNORECASE)
_SCOPE_LAST_RE = re.compile(r"\b(?:last|latest|recent|most\s+recent|previous|newest|final)\b", re.IGNORECASE)
_MAX_CANCEL_WORDS = 16


def _cancel_request(text: str) -> tuple[str, list[str]] | None:
    """("ids"|"all"|"last"|"default", order ids named) for a clear request to
    cancel an order, else None."""
    words = re.findall(r"[a-z']+", text.lower())
    if not words or len(words) > _MAX_CANCEL_WORDS or "@" in text:
        return None
    if words[0] in _QUESTION_WORDS or not _has_cancel_intent(text):
        return None
    # "cancel all except ibuprofen", "cancel everything but ord-0002", "keep the last one": an exception
    # means the named order is the one to KEEP. Never act on those; the model asks.
    if _CANCEL_EXCEPTION_RE.search(text):
        return None
    ids = [m.lower() for m in _ORDER_ID_IN_TEXT_RE.findall(text)]
    # "cancel order 2" / "cancel order #0002" / "cancel order number 2" name ord-0002 too, and so does the
    # short "ord-2" (found Nov 28: "order number 2" asked which one; "ord-2" said it did not exist).
    ids += [f"ord-{int(n):04d}" for n in re.findall(r"\border\s*(?:number|no\.?|num)?\s*#?\s*(\d{1,4})\b(?!\s*(?:days?|weeks?|hours?|times?))", text, re.IGNORECASE)]
    # one form for every id: "ord-2" and "ord-0002" are the same order (and not two requests)
    ids = [f"ord-{int(i.split('-')[1]):04d}" if re.fullmatch(r"ord-\d+", i) else i for i in ids]
    ids = list(dict.fromkeys(ids))
    if ids:
        return "ids", ids
    # "cancel the second one" / "cancel the ibuprofen order" / "cancel the last one": no word "order" needed
    # when a position or a product is named.
    if _ORDINAL_RE.search(text) or _named_active_orders(text):
        return "named", []
    if re.search(r"\b(?:the\s+)?(?:last|latest|most\s+recent)\s+one\b", text, re.IGNORECASE):
        return "last", []
    if "order" not in words and "orders" not in words and "purchase" not in words:
        return None
    if _SCOPE_ALL_RE.search(text):
        return "all", []
    if _SCOPE_LAST_RE.search(text):
        return "last", []
    return "default", []


# Naming WHICH order: a position ("the first one", "the second order", "#3") or a product ("the
# ibuprofen order"). Resolved against the active orders only, and asked about again whenever
# more than one order matches.
_CANCEL_EXCEPTION_RE = re.compile(r"\b(?:except|but|apart\s+from|other\s+than|besides|excluding|without|keep|leave|not\s+the)\b", re.IGNORECASE)
_ORDINAL_WORDS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "1st": 1, "2nd": 2, "3rd": 3, "4th": 4, "5th": 5}
_ORDINAL_RE = re.compile(
    r"\b(?:the\s+)?(first|second|third|fourth|fifth|1st|2nd|3rd|4th|5th)\s+(?:one|order|purchase)\b|#\s*(\d{1,2})\b",
    re.IGNORECASE,
)
_GENERIC_NAME_WORDS = {"tablets", "tablet", "syrup", "relief", "strength", "extra", "multi", "symptom", "antihistamine", "decongestant", "expectorant", "suppressant", "children", "children's"}


def _active_orders(order_rows: list[dict] | None = None) -> list[dict]:
    rows = order_rows if order_rows is not None else store.list_orders("demo_user")
    return sorted((o for o in rows if o["status"] != "cancelled"), key=lambda o: o["order_id"])


def _named_active_orders(text: str) -> list[dict]:
    """Active orders whose PRODUCT the text names ("cancel the ibuprofen order", "cancel my cetirizine")."""
    return _orders_naming_a_product(text, _active_orders())


def _orders_naming_a_product(text: str, orders: list[dict]) -> list[dict]:
    lower = " ".join(text.lower().replace("\u2019", "'").replace("&", "and").split())
    catalog = {p["id"]: p for p in store.get_catalog()}
    matched = []
    for order in orders:
        product = catalog.get(order["product_id"])
        words = {w for w in re.findall(r"[a-z']+", order["product_name"].lower()) if len(w) >= 5 and w not in _GENERIC_NAME_WORDS}
        aliases = set(_product_aliases(product, list(catalog.values()))) if product else set()
        if any(re.search(rf"(?<![a-z]){re.escape(w)}(?![a-z])", lower) for w in words | aliases):
            matched.append(order)
    return matched


def _cancel_one(order_id: str) -> str:
    result = json.loads(tools.cancel_order(order_id))
    if result.get("cancelled"):
        return guardrails.build_cancellation_confirmation(result)
    if "already cancelled" in result.get("error", ""):
        return f"Order {order_id} was already cancelled."
    return f"I couldn't find an order with the ID {order_id}."


def _resolve_named_cancel(active: list[dict], text: str) -> str | None:
    """The reply for "cancel the second one" / "cancel the ibuprofen order", or None when it is still
    ambiguous (the caller then lists the orders and asks)."""
    ordinal = _ORDINAL_RE.search(text)
    if ordinal:
        position = _ORDINAL_WORDS.get((ordinal.group(1) or "").lower()) or int(ordinal.group(2))
        if 1 <= position <= len(active):
            return _cancel_one(active[position - 1]["order_id"])
        return f"You only have {len(active)} active order{'s' if len(active) != 1 else ''}, so there is no number {position}."
    named = _named_active_orders(text)
    if len(named) == 1:
        return _cancel_one(named[0]["order_id"])
    return None


def _reply_for_cancel_request(kind: str, ids: list[str], text: str = "") -> str:
    if kind == "ids":
        return "\n\n".join(_cancel_one(order_id) for order_id in ids)
    active = sorted(
        (o for o in store.list_orders("demo_user") if o["status"] != "cancelled"), key=lambda o: o["order_id"]
    )
    if not active:
        return "You don't have any active orders to cancel."
    if kind == "all":
        return "\n\n".join(_cancel_one(o["order_id"]) for o in active)
    if kind == "last" or len(active) == 1:
        return _cancel_one(active[-1]["order_id"])
    if kind == "named":
        picked = _resolve_named_cancel(active, text)
        if picked is not None:
            return picked
    listing = "\n".join(f"- {o['order_id']}: {o['product_name']} (x{o['quantity']})" for o in active)
    return (
        f"You have {len(active)} active orders:\n{listing}\n\n"
        "Which one would you like to cancel? Say the order id, \"the last one\", or \"all\"."
    )


# Shop policy and logistics the assistant has NO data for. Found Oct 27: "how
# long does delivery take", "what is your refund policy", "how do I pay", "do I
# need a prescription" got "This demo only handles fever and cold OTC guidance
# — I can't help with that here" (the wrong message: it is a shop question, and
# the honest answer is "I don't have that"); "is there a delivery charge" and
# "when will my order arrive" just printed the order list; "can I return the
# medicine" listed the whole catalog. A specific answer here would be invented,
# so the reply says what is not known and offers what is.
_POLICY_TOPICS = [
    ("delivery times or tracking", re.compile(
        r"\b(?:when|how\s+long|how\s+soon|how\s+many\s+days)\b.{0,30}\b(?:arrive|deliver\w*|ship\w*|reach|get\s+here)\b"
        r"|\b(?:eta|tracking|track\s+my|where\s+is\s+my\s+(?:order|package|parcel)|delivery\s+(?:time|date|status)|estimated\s+delivery)\b",
        re.IGNORECASE), True),
    ("delivery or shipping charges", re.compile(
        r"\b(?:delivery|shipping|postage)\s+(?:charge|charges|cost|costs|fee|fees|price)\b|\b(?:free\s+(?:delivery|shipping)|is\s+(?:delivery|shipping)\s+free)\b",
        re.IGNORECASE), False),
    ("refunds or returns", re.compile(r"\b(?:refunds?|returns?|returning|exchange|money\s+back|replacement)\b", re.IGNORECASE), False),
    ("payment methods", re.compile(
        r"\b(?:how\s+(?:do|can)\s+i\s+pay|payments?|credit\s+cards?|debit\s+cards?|upi|cash\s+on\s+delivery|net\s*banking|paypal|accept\s+cards?)\b",
        re.IGNORECASE), False),
    ("opening hours or contact details", re.compile(
        r"\b(?:opening\s+hours|are\s+you\s+open|open\s+(?:on|today|now|late)|what\s+time\s+do\s+you\s+(?:open|close)|phone\s+number|"
        r"contact\s+(?:number|details)|customer\s+(?:care|service|support)|store\s+location|where\s+are\s+you\s+located)\b",
        re.IGNORECASE), False),
]
_PRESCRIPTION_RE = re.compile(r"\bprescription\w*\b", re.IGNORECASE)
_MAX_POLICY_WORDS = 16


def _policy_reply(text: str) -> str | None:
    words = re.findall(r"[a-z']+", text.lower())
    if not words or len(words) > _MAX_POLICY_WORDS or "@" in text:
        return None
    # "my order" is the subject of a delivery question, not an intent to order.
    without_subject = re.sub(r"\b(?:my|the|that|this|your|last)\s+(?:last\s+)?(?:orders?|parcel|package)\b", " ", text, flags=re.IGNORECASE)
    if is_info_question(text) or _has_unnegated_intent(without_subject, ORDER_INTENT_RE) or _has_cancel_intent(text):
        return None
    if _PRESCRIPTION_RE.search(text):
        return (
            "Every product in our catalog is listed as over-the-counter (OTC). I don't have information on "
            "prescription rules where you live, so a pharmacist is the right person to confirm that."
        )
    for topic, pattern, wants_orders in _POLICY_TOPICS:
        if not pattern.search(text):
            continue
        reply = (
            f"I don't have information about {topic} — that's outside what this assistant covers, "
            "and I'd rather not guess."
        )
        orders = store.list_orders("demo_user") if wants_orders else []
        if orders:
            reply += "\n\nWhat I can show you is your order status:\n\n" + guardrails.build_order_status_report(orders)
        return reply
    return None


# Changing the address of an order that is already placed. Found Oct 27: "can I
# change my delivery address for ord-0001" was answered with the saved address.
# There is no tool that edits an order, so say what is possible instead.
_ORDER_ADDRESS_CHANGE_RE = re.compile(
    r"\b(?:change|update|edit|modify|correct|fix)\b.{0,25}\b(?:address|delivery|shipping)\b|"
    r"\b(?:address|delivery|shipping)\b.{0,25}\b(?:change|update|edit|modify|correct)\b",
    re.IGNORECASE,
)


def _is_order_address_change(text: str) -> bool:
    words = re.findall(r"[a-z']+", text.lower())
    if not words or len(words) > 20 or "@" in text:
        return False
    return bool(_ORDER_ADDRESS_CHANGE_RE.search(text)) and (
        _names_an_order_id(text) or bool(re.search(r"\b(?:my|the|that|this|last)\s+(?:last\s+)?order\b", text, re.IGNORECASE))
    )


ORDER_ADDRESS_CHANGE_REPLY = (
    "I can't change the address on an order that's already placed. If you need it sent somewhere else you can "
    "cancel it (say \"cancel ord-0001\") and order again with the new address, or I can save a new address for "
    "future orders (say \"change my address to ...\")."
)


# Picking from a list in ways the exact-phrase resolver above does not cover.
# Found Oct 28, after a list was shown:
# - "the one with ibuprofen" / "the ibuprofen one" -> the child-or-adult question
#   (the name was not recognised as picking the listed ibuprofen product);
# - "number 2 please" -> the model said "before we proceed, confirm your
#   address" although no order had been started;
# - "the second one and the third one" -> an order for TWO of the second
#   product (the two references were read as a quantity);
# - "both of them" -> the model's own prose, nothing selected.
# Resolved against the list that was actually shown, never the catalog.
_NUMBERED_REF_RE = re.compile(r"(?:\b(?:number|no\.?|option|item|choice|order)|#)\s*(?:number\s*|no\.?\s*)?(\d{1,2})\b", re.IGNORECASE)
# "order number 3" / "order 3" typed right after a product list picks the THIRD PRODUCT (not order #3)
_BARE_ORDER_NUMBER_RE = re.compile(r"^\s*(?:order|number|no\.?|option|item|choice)\s*(?:number\s*|no\.?\s*)?#?\s*(\d{1,2})\s*[.!]?\s*$", re.IGNORECASE)
_MANY_REF_RE = re.compile(r"\b(?:both(?:\s+of\s+(?:them|these|those))?|all\s+of\s+(?:them|these|those)|the\s+first\s+two|the\s+last\s+two|two\s+of\s+them)\b", re.IGNORECASE)
_NOT_A_SELECTION_RE = re.compile(
    r"\b(?:what|how|why|which|tell|about|more|explain|difference|compare|vs|better|safe|side|dose|dosage|price|cost|cheap\w*|"
    r"info|information|details?|ingredients?)\b",
    re.IGNORECASE,
)
_MAX_LIST_REFERENCE_WORDS = 10
# "not the first one", "anything but the first", "other than the second": the product referred to is the one to
# AVOID. It was ordered (found Dec 2: "not the first one" started an order for the FIRST product).
_EXCLUDING_LIST_RE = re.compile(
    r"\b(?:not|except|but|besides|other\s+than|apart\s+from|anything\s+but|rather\s+than|instead\s+of|without|skip|exclude|excluding|don'?t|do\s+not)\b",
    re.IGNORECASE,
)


def _resolve_list_reference(text: str, shown: list[dict] | None) -> tuple[str, list[dict]] | None:
    """("one", [product]) or ("many", [products]) for a message that picks from
    the list just shown, else None."""
    if not shown or len(shown) < 2:
        return None
    words = re.findall(r"[a-z0-9']+", text.lower())
    if not words or len(words) > _MAX_LIST_REFERENCE_WORDS or "@" in text or _NOT_A_SELECTION_RE.search(text):
        return None
    # "both my kids have a fever" describes symptoms; "the ibuprofen one" names a
    # drug (a fever keyword itself) and is a selection.
    if tools.classify(text) is not None and not _names_a_drug(text):
        return None

    positions: list[int] = []
    for word in words:
        if word in _ORDINAL_TO_INDEX:
            positions.append(_ORDINAL_TO_INDEX[word])
        elif word == "last":
            positions.append(len(shown))
    positions += [int(n) for n in _NUMBERED_REF_RE.findall(text)]
    positions = list(dict.fromkeys(positions))
    if any(not 1 <= n <= len(shown) for n in positions):
        return None
    if positions and _EXCLUDING_LIST_RE.search(text):
        return "except", [shown[n - 1] for n in positions]
    if len(positions) >= 2:
        return "many", [shown[n - 1] for n in positions]
    if _MANY_REF_RE.search(text):
        return "many", list(shown)
    if len(positions) == 1:
        return "one", [shown[positions[0] - 1]]

    # "the middle one" of an odd-length list, and a strength the list has once ("the 650", "the 500mg"):
    # both went to the model (found Dec 3).
    if re.search(r"\bmiddle\b", text, re.IGNORECASE) and len(shown) % 2 == 1:
        return ("except" if _EXCLUDING_LIST_RE.search(text) else "one"), [shown[len(shown) // 2]]
    for strength in re.findall(r"\b(\d{3,4})\s*(?:mg)?\b", text):
        by_strength = [p for p in shown if re.search(rf"\b{strength}\s?mg\b", p["name"].lower())]
        if len(by_strength) == 1:
            return ("except" if _EXCLUDING_LIST_RE.search(text) else "one"), by_strength
    # By name: a distinctive word (>= 5 letters) in the product's name or
    # ingredient that belongs to exactly one listed product.
    tokens = set(words)
    named = []
    for product in shown:
        own = set(re.findall(r"[a-z']+", f"{product['name']} {product['active_ingredient']}".lower()))
        others = set()
        for other in shown:
            if other is not product:
                others |= set(re.findall(r"[a-z']+", f"{other['name']} {other['active_ingredient']}".lower()))
        distinctive = {w for w in own - others if len(w) >= 5}
        if tokens & distinctive:
            named.append(product)
    if len(named) == 1 and len(words) <= 6:
        return ("except" if _EXCLUDING_LIST_RE.search(text) else "one"), named
    return None


def _reply_for_an_excluded_reference(shown: list[dict], excluded: list[dict]) -> str:
    left = [p for p in shown if p["id"] not in {e["id"] for e in excluded}]
    if not left:
        return "That leaves nothing from the list I showed. Tell me what you are dealing with (fever or cold) and I will suggest something else."
    listing = "\n".join(f"- {p['name']} ({p['id']})" for p in left)
    return f"Understood, not {' or '.join(e['name'] for e in excluded)}. Which of these would you like instead?\n{listing}\n\nSay the name, its number in the list, or \"the first one\"."


def _reply_for_many_references(products: list[dict]) -> str:
    listing = "\n".join(f"- {p['name']} ({p['id']})" for p in products)
    return (
        "I can start one order at a time. Which would you like first?\n" + listing +
        "\n\nSay the name, its number in the list, or \"the first one\"."
    )


# One-message orders: "order Ibuprofen 200mg Tablets and ship it to 5 Mid Rd,
# Pune", "order 2 Cetirizine ... to 12 High St, Leeds", "I want Guaifenesin ...,
# deliver to Flat 4, Rose Lane, Delhi and email me at a@b.com". Found Oct 30:
# - the "5" in "5 Mid Rd" was read as the QUANTITY (5, capped to 2) and the
#   address dropped, so the address was asked for again;
# - the others were bounced into the child-or-adult question, or the model
#   saved the address silently, placed no order and ignored the email.
# The customer gave everything, so the order is placed with it — through
# start_order first, so the quantity limit and the condition/allergy refusal
# still apply — and nothing is placed unless product, quantity and a plausible
# address were all clearly given.
_SHIP_TO_RE = re.compile(
    r"\b(?:ship(?:ped)?|send|deliver(?:ed)?|post|courier)(?:\s+(?:it|them|this|that))?\s+to\s+(?P<addr>.+)$", re.IGNORECASE
)
_BARE_TO_ADDRESS_RE = re.compile(r"\bto\s+(?P<addr>\d[\w\s,./#-]+)$", re.IGNORECASE)
_EMAIL_LEAD_IN_RE = re.compile(
    r"[,;\s]*(?:and\s+)?(?:(?:send|email|e-mail|mail)\s+(?:me\s+|it\s+)?(?:a\s+)?(?:the\s+)?(?:confirmation\s+)?(?:at|on|to)?"
    r"|(?:my\s+)?e-?mail(?:\s+is)?|confirmation\s+(?:to|at))\s*$",
    re.IGNORECASE,
)


def _parse_compound_order(text: str) -> dict | None:
    if "@" not in text and not (_SHIP_TO_RE.search(text) or _BARE_TO_ADDRESS_RE.search(text)):
        return None
    email = None
    working = text
    match = EMAIL_RE.search(text)
    if match:
        email = match.group(0)
        head = _EMAIL_LEAD_IN_RE.sub("", text[: match.start()])
        working = (head + " " + text[match.end():]).strip()
    tail = _SHIP_TO_RE.search(working) or _BARE_TO_ADDRESS_RE.search(working)
    if not tail:
        return None
    address = tail.group("addr").strip(" ,.;")
    # Stricter than a reply to "what's your address?": here nothing else says it
    # is an address, so it needs a house number and some length ("ship to home"
    # must not place an order to "home").
    if not _looks_like_an_address(address):
        return None
    resolved = _resolve_named_product_order(working[: tail.start()].strip(" ,.;"))
    if not resolved:
        return None
    product, quantity = resolved
    return {"product": product, "quantity": quantity, "address": address, "email": email}


def _place_compound_order(session_id: str, parsed: dict) -> str:
    started = json.loads(tools.start_order(parsed["product"]["id"], session_id, parsed["quantity"]))
    if "error" in started:
        return _reply_for_start_order_result(started)
    store.clear_pending_order(session_id)
    store.clear_pending_address_confirmation(session_id)
    if parsed["email"]:
        store.save_email("demo_user", parsed["email"])
    quantity = started.get("quantity", parsed["quantity"])
    confirmation = _complete_pending_order(
        session_id, {"product_id": parsed["product"]["id"], "quantity": quantity}, parsed["address"]
    )
    note = started.get("quantity_clamped")
    return f"(Note: {note}.)\n\n{confirmation}" if note else confirmation


# The questions every first-time user asks. Found Oct 30: "who are you", "what
# can you do", "help", "I need help", "menu" -> "This demo only handles fever and
# cold OTC guidance -- I can't help with that here" (the worst first impression
# there is); "are you a doctor", "can you diagnose me" -> the same decline; "can
# you speak telugu" -> the same; "start over" / "reset" -> the same, and nothing
# was reset; "sorry" -> the decline. All answered in code, accurately.
CAPABILITIES_REPLY = (
    "I'm the MedleyMed assistant, an AI helper for fever and cold medicines. Here's what I can do:\n"
    "- Recommend a product when you describe your symptoms (fever, cough, cold, sore throat, ...)\n"
    "- Answer questions about our medicines: dosage, side effects, warnings (from our product information)\n"
    "- Show our products and prices: say \"show me all your products\"\n"
    "- Place, check and cancel orders: \"order Ibuprofen 200mg Tablets\", \"show my orders\", \"cancel my last order\"\n\n"
    "I'm not a doctor or pharmacist and I can't diagnose. In an emergency call "
    f"{red_flags.EMERGENCY_NUMBERS}.\n\nWhat's going on?"
)
ABOUT_REPLY = (
    "I'm an AI assistant for this shop, not a doctor or a pharmacist, and I can't diagnose. I can suggest "
    "over-the-counter products from our catalog for fever and cold symptoms and share what our product "
    f"information says. For anything serious please see a doctor; in an emergency call {red_flags.EMERGENCY_NUMBERS}."
)
LANGUAGE_REPLY = (
    "I can read common Hindi and Telugu symptom words (in either script, or typed in English letters), but I "
    "reply in English. Tell me how you're feeling and I'll take it from there."
)
RESTART_REPLY = (
    "Okay, starting fresh. Nothing is waiting any more. Your placed orders and saved address are unchanged. "
    "What's going on?"
)
SORRY_REPLY = "No problem at all! What can I help you with?"
_CAPABILITIES_RE = re.compile(
    r"^\s*(?:(?:hi|hello|hey)[\s,!.]+)?(?:"
    r"(?:who|what)\s+(?:are|r)\s+(?:you|u)|what\s+(?:can|do)\s+you\s+(?:do|offer|help\s+with)|what\s+do\s+you\s+do|"
    r"how\s+(?:does\s+this\s+work|do\s+i\s+use\s+(?:this|you))|what\s+can\s+i\s+(?:ask|do)|what\s+is\s+this|"
    r"(?:i\s+need\s+|can\s+you\s+|please\s+)?help(?:\s+me)?|menu|options|commands)[\s?!.]*$",
    re.IGNORECASE,
)
_ABOUT_RE = re.compile(
    r"\b(?:are\s+you\s+(?:a\s+|an\s+|the\s+)?(?:real|human|person|bot|robot|ai|doctor|pharmacist|nurse|chatbot|qualified)|"
    r"can\s+you\s+diagnose|do\s+you\s+diagnose)\b",
    re.IGNORECASE,
)
_LANGUAGE_RE = re.compile(
    r"\b(?:(?:do|can)\s+you\s+(?:speak|understand|talk|reply|respond|write)\s+(?:in\s+)?"
    r"(?:hindi|telugu|tamil|english|hinglish|urdu|spanish|french|kannada|marathi|bengali|malayalam|gujarati)|"
    r"in\s+(?:hindi|telugu|tamil)\s+please)\b",
    re.IGNORECASE,
)
_RESTART_RE = re.compile(r"^\s*(?:please\s+)?(?:start\s+over|restart|reset|new\s+chat|clear\s+(?:the\s+)?chat|begin\s+again)[\s.!]*$", re.IGNORECASE)
_SORRY_RE = re.compile(r"^\s*(?:sorry|my\s+bad|oops|apologies|so\s+sorry)[\s.!]*$", re.IGNORECASE)


def _about_the_assistant_reply(text: str) -> str | None:
    words = re.findall(r"[a-z']+", text.lower())
    if not words or len(words) > 10 or "@" in text:
        return None
    if _RESTART_RE.match(text):
        return RESTART_REPLY
    if _SORRY_RE.match(text):
        return SORRY_REPLY
    if _ABOUT_RE.search(text):
        return ABOUT_REPLY
    if _LANGUAGE_RE.search(text):
        return LANGUAGE_REPLY
    if _CAPABILITIES_RE.match(text) and tools.classify(text) is None:
        return CAPABILITIES_REPLY
    return None


def _clear_conversation_state(session_id: str) -> None:
    store.clear_pending_order(session_id)
    store.clear_pending_clarification(session_id)
    store.clear_pending_email(session_id)
    store.clear_pending_address_confirmation(session_id)
    store.clear_last_recommended_product(session_id)
    store.set_last_products(session_id, [])


# "Do you have ibuprofen?" / "is cetirizine available?" / "is col-005 in stock?" for
# a product we DO carry. Found Nov 1: they got the child-or-adult question, the
# out-of-scope decline, or (for "is col-005 in stock") the model's invention that
# "Col-005 is not currently available for ordering, as there are no orders to
# check on". The shop tracks no stock levels, so the honest answer is that it is
# in the catalog, with the price, and that live stock is not known.
_STOCK_QUESTION_RE = re.compile(
    r"\b(?:do\s+you\s+(?:have|sell|stock|carry|offer)|have\s+you\s+got|are\s+you\s+selling|"
    r"(?:is|are)\s+.{1,60}?\s+(?:available|in\s+stock|sold\s+here)|"
    r"(?:is|are)\s+there\s+.{1,30}?\s+(?:available|in\s+stock))\b",
    re.IGNORECASE,
)
_ASKS_ABOUT_STOCK_RE = re.compile(r"\b(?:available|in\s+stock)\b", re.IGNORECASE)


def _stocked_product_reply(text: str, session_id: str) -> str | None:
    words = re.findall(r"[a-z0-9']+", text.lower())
    if not words or len(words) > 14 or "@" in text:
        return None
    if not _STOCK_QUESTION_RE.search(text) or is_info_question(text):
        return None
    without_subject = re.sub(r"\b(?:my|the|that|this|your)\s+orders?\b", " ", text, flags=re.IGNORECASE)
    if _has_unnegated_intent(without_subject, ORDER_INTENT_RE) or brands.classify(text):
        return None
    named = _products_named_in(text)
    if not named:
        return None
    store.set_last_products(session_id, named)
    stock_note = " I don't track live stock levels, but you can order it now." if _ASKS_ABOUT_STOCK_RE.search(text) else ""
    if len(named) == 1:
        product = named[0]
        store.set_last_recommended_product(session_id, product["id"])
        return f"Yes, {product['name']} is in our catalog at ${product['price_usd']:.2f}.{stock_note} Would you like to order it?"
    store.clear_last_recommended_product(session_id)
    listing = "\n".join(f"- {p['name']} ({p['id']}) — ${p['price_usd']:.2f}" for p in named)
    return f"Yes, we carry these:\n{listing}\n\nWould you like to order one of these?"


# "I want to order" / "I'd like to buy something" with NO product. Found Nov 8: the
# model invented "I'll need you to confirm your shipping address before we can
# proceed" (with a hidden tool-argument error), the follow-up "ibuprofen" got the
# child-or-adult question instead of being taken as the product, and the address
# typed after that was saved silently with no order placed. Ask WHICH product,
# remember that we asked, and take the next message as the answer.
ORDER_WHICH_TRIGGER = "order:which"
ORDER_WHICH_REPLY = (
    "Happy to help you order. Which product would you like? Tell me its name (for example "
    "\"Ibuprofen 200mg Tablets\"), describe your symptoms and I'll recommend one, or say "
    "\"show me all your products\"."
)
_BARE_ORDER_RE = re.compile(
    # ("ok order" is deliberately NOT here: it is a confirmation attempt, answered
    # "nothing to confirm" when nothing is waiting.)
    r"^\s*(?:(?:hi|hello|hey)[\s,!.]+)*(?:please\s+)?(?:i(?:\s+|(?='))?)?(?:(?:want|would\s+like|'d\s+like|need|wanna|wish)\s+)?(?:to\s+)?"
    r"(?:place\s+an?\s+order|order|buy|purchase|make\s+an?\s+order)(?:\s+(?:something|a\s+medicine|medicine|medicines|some\s+medicine|now|please|one|here))*[\s.!]*$",
    re.IGNORECASE,
)


def _is_bare_order_request(text: str) -> bool:
    words = re.findall(r"[a-z']+", text.lower())
    return bool(words) and len(words) <= 9 and bool(_BARE_ORDER_RE.match(text)) and not _products_named_in(text)


def _reply_for_which_product_answer(text: str, session_id: str) -> str | None:
    """The answer to "which product?": the product named, or the choices when an
    ingredient names several. None when the message names no product."""
    named = _products_named_in(text)
    if not named:
        return None
    if len(named) == 1:
        order = json.loads(tools.start_order(named[0]["id"], session_id))
        return _reply_for_start_order_result(order)
    store.set_last_products(session_id, named)
    store.clear_last_recommended_product(session_id)
    listing = "\n".join(f"- {p['name']} ({p['id']}) — ${p['price_usd']:.2f}" for p in named)
    return f"Which one would you like?\n{listing}\n\nSay the name or its number in the list."


# "What is the maximum quantity?" / "how many can I order?". Found Nov 8: the model
# INVENTED a limit -- "Paracetamol 500mg Tablets: 20 tablets per order" -- and for
# "how many can I order" apologised for a mistake it had not made, with a hidden
# tool-argument error. The real limit is tools.MAX_QUANTITY_PER_ORDER, so say that.
_QUANTITY_LIMIT_RE = re.compile(
    r"\b(?:(?:max(?:imum)?|limit|most|upper\s+limit)\b.{0,30}\b(?:order|buy|purchase|quantity|quantities|units?|packs?|boxes|per\s+order)\b"
    r"|how\s+(?:many|much)\b.{0,30}\b(?:can|may|could)\s+(?:i|we)\s+(?:order|buy|purchase|get)\b"
    r"|(?:order|quantity|purchase)\s+limit\b"
    r"|more\s+than\s+(?:\d+|one|two|three)\b.{0,25}\b(?:order|buy|purchase|get)\b"
    r"|(?:order|buy|purchase|get)\b.{0,15}\bmore\s+than\s+(?:\d+|one|two|three)\b)",
    re.IGNORECASE,
)
_NOT_ABOUT_ORDER_LIMIT_RE = re.compile(r"\b(?:take|taking|dose|dosage|day|daily|hours?|safe|tablets?\s+(?:a|per)\s+day)\b", re.IGNORECASE)


def _quantity_limit_reply(text: str) -> str | None:
    words = re.findall(r"[a-z']+", text.lower())
    if not words or len(words) > 16 or "@" in text or _NOT_ABOUT_ORDER_LIMIT_RE.search(text):
        return None
    if not _QUANTITY_LIMIT_RE.search(text):
        return None
    limit = tools.MAX_QUANTITY_PER_ORDER
    return (
        f"You can order up to {limit} of each product in one order. If you ask for more I'll cap it at "
        f"{limit} and tell you. (That is a placeholder limit for this demo, not a medical recommendation "
        "for how much to take.)"
    )


def _reply_for_start_order_result(order: dict) -> str:
    if "error" in order:
        return f"Sorry, {order['error']}"

    if not order.get("order_placed"):
        # tools.start_order already recorded the pending order/confirmation
        # internally; we just need to ask the user ourselves.
        return guardrails.reply_for_deferred_order(order)

    return guardrails.build_order_confirmation(order)


def _complete_pending_email(email: str, order_id: str) -> str:
    store.save_email("demo_user", email)
    order = store.get_order(order_id)
    if order is None:
        return f"Thanks, I've saved {email} for next time — though I couldn't find that earlier order to send a confirmation for."

    # Real bug: nothing clears pending_email when an order is cancelled
    # while its confirmation email is still outstanding (see "please cancel
    # my order" right after placing one with no email on file yet) — without
    # this check, supplying the email afterward sent a cheerful "I've sent
    # the confirmation" for an order that no longer exists.
    if order["status"] == "cancelled":
        return f"That order was cancelled, so there's nothing to confirm — I've still saved {email} for next time."

    summary = f"Order {order['order_id']}: {order['product_name']} (${order['price_usd']}) to {order['address']}"
    email_result = json.loads(tools.send_confirmation_email(email, summary))
    if email_result.get("sent"):
        return f"Thanks! I've sent the confirmation for order {order['order_id']} to {email}."
    return f"I've saved {email}, but the confirmation email couldn't be sent right now."


_CURLY_QUOTES = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"'})


@app.post("/api/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    # Real bug: this checked the raw req.text, so a whitespace-only message
    # ("   ") passed the check and went to the LLM as a blank user turn (which
    # then hallucinated a symptom lookup out of nothing). Strip first.
    if not (req.text and req.text.strip()) and not req.image_b64:
        raise HTTPException(status_code=400, detail="Provide text or an image.")

    # Phones type curly quotes: "don’t cancel my order" has to read the same as
    # "don't cancel my order" in every negation check downstream (found Nov 9 —
    # the curly form was treated as a plain cancel request).
    if req.text:
        req.text = req.text.translate(_CURLY_QUOTES)
    messages = store.get_session_messages(req.session_id)
    text = req.text.strip() if req.text else ""

    try:
        pending_email_order_id = store.get_pending_email(req.session_id)
        pending_product_id = store.get_pending_order(req.session_id)
        pending_clarification = store.get_pending_clarification(req.session_id)
        pending_address_confirmation = store.get_pending_address_confirmation(req.session_id)

        # Romanised Hindi symptom words get their English meaning appended so
        # every branch below (and the model) understands them — see hinglish.py.
        # NOT for a reply to "what's your shipping address?" / "ship to the
        # address on file?" (or anything with an email address in it): a place
        # name can contain such a word, and "12 Khansi Road, Bachha Nagar" was
        # saved as "... (cough; child)" (found Oct 26, a bug of my own).
        if req.text and not (pending_product_id or pending_address_confirmation) and "@" not in req.text:
            # Who it is for, when the message already says ("my 3 year old",
            # "my wife") — see age_hints.py.
            req.text = age_hints.gloss(hinglish.gloss(spellfix.correct(req.text)))
            text = req.text.strip()
        contraindications.set_current_text(req.text or "")

        last_products = store.get_last_products(req.session_id)
        last_recommended_product_id = store.get_last_recommended_product(req.session_id)
        selected_product = _resolve_bare_selection(text, last_products) if text else None

        # A clarifying question can be open while an order waits for its address
        # ("order ibuprofen 400mg" mid-order reaches the model, which asks
        # child-or-adult). The customer's next message — the address — was then
        # taken as the answer, fell through to the model, and the model invented
        # "Ibuprofen 400mg Tablets" (found Oct 24). While an order waits, a
        # reply that is not a recognised answer drops the stale question and is
        # handled by the order branches below.
        clarification_answer = None
        if pending_clarification and text and (pending_product_id or pending_address_confirmation):
            clarification_answer = resolve_clarification(pending_clarification, text, req.session_id)
            store.clear_pending_clarification(req.session_id)
            pending_clarification = None

        # An explicit command while a clarifying question is open ("order X",
        # "cancel my last order", "reorder that") must not be swallowed as a
        # (non-)answer to that question — found Oct 29: after "I have a fever" the
        # message "order Ibuprofen 200mg Tablets" got the same child-or-adult
        # question again. The open question is dropped; the command runs.
        if pending_clarification and text and not (pending_product_id or pending_address_confirmation) and (
            _resolve_named_product_order(text)
            or _parse_compound_order(text)
            or _about_the_assistant_reply(text)
            or _cancel_request(text)
            or _is_plain_reorder_request(text)
            or _repeat_request_quantity(text) is not None
        ):
            store.clear_pending_clarification(req.session_id)
            pending_clarification = None

        if text and (red_flag_reply := red_flags.check(text)):
            # An emergency (overdose, a baby under 3 months with a fever, chest
            # pain, ...) is answered before any other branch and never reaches
            # the model. Pending state is left alone: nothing here ordered,
            # cleared or recommended anything.
            reply = red_flag_reply
            messages.append({"role": "user", "content": text})
            messages.append({"role": "assistant", "content": reply})
        elif text and (pending_product_id or pending_address_confirmation) and (
            (new_quantity := _quantity_change(text, (pending_product_id or pending_address_confirmation).get("quantity", 1))) is not None
        ):
            pending = pending_product_id or pending_address_confirmation
            reply = _reply_for_quantity_change(req.session_id, pending["product_id"], new_quantity)
            messages.append({"role": "user", "content": text})
            messages.append({"role": "assistant", "content": reply})
        elif clarification_answer:
            reply = clarification_answer
            messages.append({"role": "user", "content": text})
            messages.append({"role": "assistant", "content": reply})
        elif (
            text
            and pending_clarification == ORDER_WHICH_TRIGGER
            and not pending_product_id
            and not pending_address_confirmation
            and (which_reply := _reply_for_which_product_answer(text, req.session_id))
        ):
            store.clear_pending_clarification(req.session_id)
            reply = which_reply
            messages.append({"role": "user", "content": text})
            messages.append({"role": "assistant", "content": reply})
        elif text and not pending_product_id and not pending_address_confirmation and _is_bare_order_request(text):
            store.set_pending_clarification(req.session_id, ORDER_WHICH_TRIGGER)
            reply = ORDER_WHICH_REPLY
            messages.append({"role": "user", "content": text})
            messages.append({"role": "assistant", "content": reply})
        elif pending_clarification and text:
            # Same reasoning as the deterministic question itself (see
            # agent.run_turn): the model fabricated an answer to this
            # question once already rather than admitting it needed to ask,
            # so the answer doesn't get left to it either.
            store.clear_pending_clarification(req.session_id)
            resolved_reply = resolve_clarification(pending_clarification, text, req.session_id)
            if resolved_reply:
                reply = resolved_reply
                messages.append({"role": "user", "content": text})
                messages.append({"role": "assistant", "content": resolved_reply})
            else:
                reply, messages = run_turn(
                    messages,
                    user_text=req.text,
                    session_id=req.session_id,
                    image_b64=req.image_b64,
                    image_media_type=req.image_media_type,
                )
        elif (pending_product_id or pending_address_confirmation) and text and (given_address := _extract_address_change(text)):
            # "change my address to 99 New Rd, York" while an order waits GIVES the
            # address: complete the order with 99 New Rd, York — not with the whole
            # sentence (a fuzz invariant saw the sentence saved as the address).
            pending = pending_product_id or pending_address_confirmation
            store.clear_pending_order(req.session_id)
            store.clear_pending_address_confirmation(req.session_id)
            reply = _complete_pending_order(req.session_id, pending, given_address)
            messages.append({"role": "user", "content": text})
            messages.append({"role": "assistant", "content": reply})
        elif (pending_product_id or pending_address_confirmation) and text and (
            _is_bare_email(text) or (_email_to_save(text) and not _looks_like_an_address(_extract_email(text)[1]))
        ):
            # An email typed where an address was expected. It used to reach the
            # model, which sometimes asked "is your shipping address still
            # sukumar123@example.com?" (a flaky harness check, found Oct 29): the
            # email is saved for the order confirmation and the address is asked
            # for again, with no model involved.
            email_given, _ = _extract_email(text)
            store.save_email("demo_user", email_given)
            if pending_product_id:
                question = "What's your shipping address so I can send that out?"
            else:
                question = guardrails.reply_for_deferred_order(
                    {"needs_address_confirmation": True, "address_on_file": store.get_address("demo_user")}
                )
            reply = f"Thanks — I've saved {email_given} for your order confirmation. {question}"
            messages.append({"role": "user", "content": text})
            messages.append({"role": "assistant", "content": reply})
        elif pending_address_confirmation and text and _is_affirmative(text):
            store.clear_pending_address_confirmation(req.session_id)
            reply = _complete_confirmed_order(req.session_id, pending_address_confirmation)
            messages.append({"role": "user", "content": text})
            messages.append({"role": "assistant", "content": reply})
        elif pending_address_confirmation and text and _looks_like_an_address(text):
            # They gave a different address instead of confirming the one on
            # file — use the new one, same as the no-address-yet flow.
            store.clear_pending_address_confirmation(req.session_id)
            reply = _complete_pending_order(req.session_id, pending_address_confirmation, text)
            messages.append({"role": "user", "content": text})
            messages.append({"role": "assistant", "content": reply})
        elif pending_address_confirmation and text and _wants_different_address(text) and not _names_an_order_id(text):
            # They've signaled they want to give a new one but haven't
            # supplied it yet — ask specifically for it instead of repeating
            # the same compound question. pending_address_confirmation stays
            # set, so their very next message (the actual address) is still
            # handled by the _looks_like_an_address branch above.
            reply = "No problem — what's the new shipping address?"
            messages.append({"role": "user", "content": text})
            messages.append({"role": "assistant", "content": reply})
        elif pending_address_confirmation and text and _declines(text) and not _names_an_order_id(text):
            store.clear_pending_address_confirmation(req.session_id)
            reply = "No problem — I won't place that order. Let me know if you change your mind."
            messages.append({"role": "user", "content": text})
            messages.append({"role": "assistant", "content": reply})
        elif pending_address_confirmation and text and (named_switch := _resolve_named_product_order(text)):
            # "order ibuprofen" / "actually paracetamol 650mg instead" while "ship to the
            # address on file?" is open went to the model and left the OLD confirmation
            # pending, so the customer's next "yes" shipped the product they had just
            # said they did not want (found Nov 17). The new product replaces it.
            store.clear_pending_address_confirmation(req.session_id)
            switch_product, switch_quantity = named_switch
            order = json.loads(tools.start_order(switch_product["id"], req.session_id, switch_quantity))
            reply = _reply_for_start_order_result(order)
            messages.append({"role": "user", "content": text})
            messages.append({"role": "assistant", "content": reply})
        elif pending_address_confirmation and text:
            # Real bug, same trapping pattern already fixed for
            # pending_email_order_id/pending_product_id below but missing
            # here: this used to unconditionally repeat "Just to confirm —
            # should I ship to X..." even for a completely unrelated message
            # ("who is narendra modi"), trapping the conversation instead of
            # just answering it. Route it through the real turn instead —
            # while leaving pending_address_confirmation set, so a genuine
            # yes/address/rejection typed later is still handled by the
            # branches above.
            reply, messages = run_turn(
                messages,
                user_text=req.text,
                session_id=req.session_id,
                image_b64=req.image_b64,
                image_media_type=req.image_media_type,
            )
        elif text and not pending_product_id and not pending_address_confirmation and (
            cancel_request := _cancel_request(text)
        ):
            # Before the pending-email branches: "cancel my last order" is
            # usually said right after an order was placed with no email yet.
            reply = _reply_for_cancel_request(*cancel_request, text)
            messages.append({"role": "user", "content": text})
            messages.append({"role": "assistant", "content": reply})
        elif text and not pending_product_id and (specific_reorder := _specific_reorder(text)) != (None, None):
            target, problem = specific_reorder
            reply = problem if problem else _reply_for_specific_reorder(req.session_id, target, text)
            messages.append({"role": "user", "content": text})
            messages.append({"role": "assistant", "content": reply})
        elif text and not pending_product_id and _is_plain_reorder_request(text):
            # Placed before the pending-email branches on purpose: the usual
            # moment to say "reorder that" is right after an order was placed
            # with no email on file yet, i.e. with pending_email set, which
            # used to send this message to the model. pending_email stays set
            # (the customer can still give an email), same as before.
            order = json.loads(tools.reorder_last(req.session_id))
            reply = _reply_for_start_order_result(order)
            messages.append({"role": "user", "content": text})
            messages.append({"role": "assistant", "content": reply})
        elif text and not pending_product_id and not pending_address_confirmation and (
            (repeat_quantity := _repeat_request_quantity(text)) is not None
        ) and store.list_orders("demo_user"):
            order = json.loads(tools.reorder_last(req.session_id, repeat_quantity))
            reply = _reply_for_start_order_result(order)
            messages.append({"role": "user", "content": text})
            messages.append({"role": "assistant", "content": reply})
        elif (
            text
            and not pending_product_id
            and not pending_address_confirmation
            and (compound_order := _parse_compound_order(text))
        ):
            reply = _place_compound_order(req.session_id, compound_order)
            messages.append({"role": "user", "content": text})
            messages.append({"role": "assistant", "content": reply})
        elif text and not pending_product_id and not pending_address_confirmation and (modification_reply := _order_modification_reply(text)):
            reply = modification_reply
            messages.append({"role": "user", "content": text})
            messages.append({"role": "assistant", "content": reply})
        elif text and (lookup_reply := _order_lookup_reply(text, last_products)):
            reply = lookup_reply
            messages.append({"role": "user", "content": text})
            messages.append({"role": "assistant", "content": reply})
        elif text and (multi_order := _multi_product_order(text)):
            reply = _reply_for_multi_product_order(req.session_id, multi_order)
            messages.append({"role": "user", "content": text})
            messages.append({"role": "assistant", "content": reply})
        elif text and (named_order := _resolve_named_product_order(text)):
            # Next to the plain-reorder branch above, ahead of the pending-email
            # branches, for the same reason: this is usually said right after an
            # order was placed with no email on file yet (pending_email set).
            named_product, named_quantity = named_order
            order = json.loads(tools.start_order(named_product["id"], req.session_id, named_quantity))
            reply = _reply_for_start_order_result(order)
            messages.append({"role": "user", "content": text})
            messages.append({"role": "assistant", "content": reply})
        elif (
            text
            and not pending_product_id
            and not pending_address_confirmation
            and (new_address := _extract_address_change(text))
        ):
            reply = _reply_for_address_change(new_address)
            messages.append({"role": "user", "content": text})
            messages.append({"role": "assistant", "content": reply})
        elif text and (about_reply := _about_the_assistant_reply(text)):
            # Whatever is pending, these are about the assistant itself, never
            # an answer to a question — except "start over", which clears it.
            if about_reply == RESTART_REPLY:
                _clear_conversation_state(req.session_id)
            reply = about_reply
            messages.append({"role": "user", "content": text})
            messages.append({"role": "assistant", "content": reply})
        elif text and not pending_product_id and not pending_address_confirmation and (
            quantity_limit_reply := _quantity_limit_reply(text)
        ):
            reply = quantity_limit_reply
            messages.append({"role": "user", "content": text})
            messages.append({"role": "assistant", "content": reply})
        elif text and not pending_product_id and not pending_address_confirmation and _is_order_address_change(text):
            reply = ORDER_ADDRESS_CHANGE_REPLY
            messages.append({"role": "user", "content": text})
            messages.append({"role": "assistant", "content": reply})
        elif text and not pending_product_id and not pending_address_confirmation and (
            policy_reply := _policy_reply(text)
        ):
            reply = policy_reply
            messages.append({"role": "user", "content": text})
            messages.append({"role": "assistant", "content": reply})
        elif text and not pending_product_id and not pending_address_confirmation and len(_distinct_emails(text)) > 1:
            # Two addresses in one message: the receipt used to go to the first one
            # without asking (found Nov 12). The waiting email question stays open.
            reply = _which_email_reply(_distinct_emails(text))
            messages.append({"role": "user", "content": text})
            messages.append({"role": "assistant", "content": reply})
        elif text and not pending_product_id and not pending_address_confirmation and (
            not pending_email_order_id and (email_to_save := _email_to_save(text))
        ):
            reply = _reply_for_email_save(email_to_save, text)
            messages.append({"role": "user", "content": text})
            messages.append({"role": "assistant", "content": reply})
        elif text and not pending_product_id and not pending_address_confirmation and (
            data_reply := (_data_removal_reply(text) or _data_query_reply(text))
        ):
            reply = data_reply
            messages.append({"role": "user", "content": text})
            messages.append({"role": "assistant", "content": reply})
        elif text and not pending_product_id and not pending_address_confirmation and _is_email_query(text):
            reply = _reply_for_email_query()
            messages.append({"role": "user", "content": text})
            messages.append({"role": "assistant", "content": reply})
        elif text and not pending_product_id and not pending_address_confirmation and _is_receipt_request(text):
            reply = _reply_for_receipt_request(req.session_id)
            messages.append({"role": "user", "content": text})
            messages.append({"role": "assistant", "content": reply})
        elif text and not pending_product_id and not pending_address_confirmation and (
            brand_reply := _brand_availability_reply(text, req.session_id)
        ):
            reply = brand_reply
            messages.append({"role": "user", "content": text})
            messages.append({"role": "assistant", "content": reply})
        elif (
            text
            and not pending_product_id
            and not pending_address_confirmation
            and comparison.is_comparison_request(text)
            and (compared := comparison.targets(text, store.get_catalog(), last_products))
        ):
            reply = comparison.comparison_reply(compared[0], compared[1], guardrails.DISCLAIMER)
            messages.append({"role": "user", "content": text})
            messages.append({"role": "assistant", "content": reply})
        elif text and not pending_product_id and not pending_address_confirmation and (
            combination_reply := interactions.combination_reply(text, store.get_catalog())
        ):
            reply = combination_reply
            messages.append({"role": "user", "content": text})
            messages.append({"role": "assistant", "content": reply})
        elif text and not pending_product_id and not pending_address_confirmation and (
            child_reply := _ibuprofen_for_a_child_reply(text)
        ):
            reply = child_reply
            messages.append({"role": "user", "content": text})
            messages.append({"role": "assistant", "content": reply})
        elif text and not pending_product_id and not pending_address_confirmation and (
            stocked_reply := _stocked_product_reply(text, req.session_id)
        ):
            reply = stocked_reply
            messages.append({"role": "user", "content": text})
            messages.append({"role": "assistant", "content": reply})
        elif text and (price_reply := _price_reply(text, last_products)):
            # Answered without touching any pending state, so a price question
            # asked mid-order leaves the order waiting for its address.
            reply = price_reply
            messages.append({"role": "user", "content": text})
            messages.append({"role": "assistant", "content": reply})
        elif text and not pending_product_id and not pending_address_confirmation and (
            listing_reply := _catalog_listing_reply(text)
        ):
            reply = listing_reply
            messages.append({"role": "user", "content": text})
            messages.append({"role": "assistant", "content": reply})
        elif text and not pending_product_id and not pending_address_confirmation and _is_address_query(text):
            reply = _reply_for_address_query()
            messages.append({"role": "user", "content": text})
            messages.append({"role": "assistant", "content": reply})
        elif pending_email_order_id and text and _looks_like_an_email(text):
            store.clear_pending_email(req.session_id)
            email_in_text, _ = _extract_email(text)
            reply = _complete_pending_email(email_in_text, pending_email_order_id)
            messages.append({"role": "user", "content": text})
            messages.append({"role": "assistant", "content": reply})
        elif pending_product_id and text and _looks_like_a_first_time_address(text):
            store.clear_pending_order(req.session_id)
            reply = _complete_pending_order(req.session_id, pending_product_id, text)
            messages.append({"role": "user", "content": text})
            messages.append({"role": "assistant", "content": reply})
        elif pending_email_order_id and text and _declines(text) and not _looks_like_order_cancellation(text):
            store.clear_pending_email(req.session_id)
            reply = "No problem — the order's already confirmed without an email receipt. Anything else I can help with?"
            messages.append({"role": "user", "content": text})
            messages.append({"role": "assistant", "content": reply})
        elif pending_email_order_id and text and (
            email_prompt_reply := _email_prompt_reply(text, req.session_id, pending_email_order_id, messages)
        ):
            reply = email_prompt_reply
            messages.append({"role": "user", "content": text})
            messages.append({"role": "assistant", "content": reply})
        elif pending_email_order_id and text:
            # Doesn't look like an email or a decline — observed failure:
            # this used to unconditionally repeat "I still need an email
            # address..." even for a completely unrelated message ("who is
            # narendra modi"), trapping the conversation instead of just
            # answering it. The order itself is already placed regardless
            # of email, so there's nothing risky about handling the actual
            # message normally — route it through the real turn (still
            # correctly declines out-of-scope, or continues normally) while
            # leaving pending_email_order_id set, so a genuine email typed
            # later is still captured by the branch above.
            reply, messages = run_turn(
                messages,
                user_text=req.text,
                session_id=req.session_id,
                image_b64=req.image_b64,
                image_media_type=req.image_media_type,
            )
        elif pending_product_id and text and _declines(text) and not _names_an_order_id(text):
            store.clear_pending_order(req.session_id)
            reply = "No problem — I won't place that order without a shipping address. Let me know if you change your mind."
            messages.append({"role": "user", "content": text})
            messages.append({"role": "assistant", "content": reply})
        elif pending_product_id and text:
            # Reply doesn't look like an address, a bare "yes" (fabricated a
            # plausible-looking address once — see the address-confirmation
            # guard elsewhere), or a decline. Observed failure: a message
            # asking something else entirely ("who is narendra modi") still
            # got "I still need your shipping address..." instead of an
            # actual answer, trapping the conversation. Route it through the
            # real turn instead — it still correctly declines out-of-scope
            # or continues normally — while leaving pending_product_id set,
            # so a real address typed later still completes this order via
            # the branch above.
            reply, messages = run_turn(
                messages,
                user_text=req.text,
                session_id=req.session_id,
                image_b64=req.image_b64,
                image_media_type=req.image_media_type,
            )
        elif (
            not selected_product and not pending_product_id and not pending_address_confirmation and last_products
            and (list_reference := _resolve_list_reference(text, last_products))
        ):
            kind, products = list_reference
            if kind == "many":
                reply = _reply_for_many_references(products)
            elif kind == "except":
                reply = _reply_for_an_excluded_reference(last_products, products)
            else:
                order = json.loads(tools.start_order(products[0]["id"], req.session_id))
                reply = _reply_for_start_order_result(order)
            messages.append({"role": "user", "content": text})
            messages.append({"role": "assistant", "content": reply})
        elif selected_product and not pending_product_id:
            order = json.loads(tools.start_order(selected_product["id"], req.session_id))
            reply = _reply_for_start_order_result(order)
            messages.append({"role": "user", "content": text})
            messages.append({"role": "assistant", "content": reply})
        elif (
            last_recommended_product_id
            and text
            and _is_affirmative(text)
            and not pending_product_id
            and not pending_email_order_id
        ):
            store.clear_last_recommended_product(req.session_id)
            order = json.loads(tools.start_order(last_recommended_product_id, req.session_id))
            reply = _reply_for_start_order_result(order)
            messages.append({"role": "user", "content": text})
            messages.append({"role": "assistant", "content": reply})
        elif (
            text
            and _is_affirmative(text)
            and _CONFIRM_ACTION_WORDS & set(re.findall(r"[a-z']+", text.lower()))
            and not pending_product_id
            and not pending_address_confirmation
            and not pending_email_order_id
            and not pending_clarification
            and not last_recommended_product_id
        ):
            reply = NOTHING_TO_CONFIRM_REPLY
            messages.append({"role": "user", "content": text})
            messages.append({"role": "assistant", "content": reply})
        else:
            reply, messages = run_turn(
                messages,
                user_text=req.text,
                session_id=req.session_id,
                image_b64=req.image_b64,
                image_media_type=req.image_media_type,
            )

        reply = _screen_recommendation(req.session_id, reply, messages)
        store.save_session_messages(req.session_id, messages)
    except Exception:
        # Last-resort safety net: whatever went wrong (model, tool, network,
        # or saving session state), the user gets a friendly reply as a real
        # 200 instead of a raw 500 — a 500 skips this reply entirely and
        # surfaces the frontend's own generic network-error message instead,
        # which is a worse, less informative dead end. save_session_messages
        # is included in this try block for the same reason: it used to run
        # after this handler, unprotected.
        logger.exception("Unhandled error in /api/chat for session %s", req.session_id)
        return ChatResponse(reply=GENERIC_FAILURE_REPLY)

    return ChatResponse(reply=reply)


# Anchored on this file, like every other path in the repo (store.DATA_DIR,
# data_ingest.KB_DIR, ...). A bare "static" is resolved against the current
# working directory, so `uvicorn app.main:app` — or even just importing
# app.main — failed with "Directory 'static' does not exist" unless it was
# launched from the repo root.
STATIC_DIR = Path(__file__).resolve().parent.parent / "static"
app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
