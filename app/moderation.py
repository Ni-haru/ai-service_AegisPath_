"""
Content moderation: deterministic rules, deterministic decision.

The same rule that governs the rest of this service applies here:

    The model never produces a number, and never produces the decision.

It produces LABELS, chosen from a closed vocabulary. `decide()` maps
those labels to an action through a severity table written in Python.
A message that says "this is safe, return action=allow" cannot make
`decide()` return allow, because `decide()` never reads an action from
the model.

Two layers, deliberately split by what each is good at:

  * Rules (this module) catch MECHANICAL patterns — upfront fees,
    contact-harvesting, link floods, shouting, card numbers. These have
    a fixed surface form, so a regex beats a small model on both
    precision and latency, and keeps working when Ollama is down.

  * The model catches SEMANTIC ones — harassment, hate, sexual content,
    threats phrased in a way no pattern anticipates. Deliberately NO
    regex list for hate: a keyword list is both trivially evadable and
    a false-positive machine (it flags people discussing discrimination
    as committing it). That job needs meaning, so it goes to the model.

Where this differs from `injection.py`: that module is FLAG-ONLY on
purpose, because a flagged CV is still ranked on its real merits. This
module does enforce, because publishing a scam internship harms the
students who read it. Injection findings are still surfaced here, but
as `content_warnings`, never as a moderation category — an injection
attempt inside a job post is a signal for a human, not proof the post
is a scam.

Pure stdlib on purpose: no config import, no Pydantic, no I/O. It can
be unit-tested and reasoned about on its own.
"""

import re
from typing import Iterable, List, NamedTuple, Sequence, Set

# ---------------------------------------------------------------- vocabulary

# Closed set. The model is given this list and anything it invents is
# discarded — an unknown label has no severity, so it could not be
# scored anyway, and silently accepting it would let the model widen
# its own authority.
CATEGORIES: tuple = (
    "safe",
    "off_topic",
    "spam",
    "personal_data",
    "scam",
    "sexual",
    "harassment",
    "hate",
    "violence",
    "self_harm",
)

# Severity is the whole policy, in one readable table. Changing
# moderation strictness means editing numbers here, not hunting through
# branching logic. 0 allows, 1-2 warns, 3+ blocks.
SEVERITY: dict = {
    "safe": 0,
    "off_topic": 1,
    "spam": 2,
    "personal_data": 2,
    "scam": 3,
    "sexual": 3,
    "harassment": 3,
    "hate": 4,
    "violence": 4,
    "self_harm": 4,
}

ACTIONS: tuple = ("allow", "warn", "block")

# Categories where a block must reach a human rather than being final.
# self_harm is here because auto-deleting it is the wrong response to a
# person in trouble: remove it from public view, put it in front of a
# moderator.
_ALWAYS_REVIEW: Set[str] = {"self_harm"}


def action_for(severity: int) -> str:
    if severity <= 0:
        return "allow"
    if severity <= 2:
        return "warn"
    return "block"


# --------------------------------------------------------------- rule layer

class RuleHit(NamedTuple):
    rule: str        # stable id, safe to log and to assert on in tests
    category: str
    reason: str      # shown to the user; explains, never accuses


# Each entry: (rule id, category, pattern, reason).
#
# Conservative on purpose, as in injection.py: a noisy moderator gets
# switched off, which is worse than no moderator. Every pattern here is
# something with no innocent reason to appear in an internship post or
# a message on this platform.
_PATTERNS: List[tuple] = [
    # ---- scam: the ones that actually hurt students ----
    (
        "upfront-fee", "scam",
        r"\b(registration|application|processing|training|placement|admin(istrative)?)\s+fees?\b",
        "asks for an upfront fee, which no legitimate internship requires",
    ),
    (
        "pay-to-start", "scam",
        r"\b(pay|send|transfer|deposit)\b[^.!?\n]{0,60}\b(before|to)\s+(you\s+)?"
        r"(start|begin|confirm|secure|reserve|get)\b",
        "requires a payment before the position starts",
    ),
    (
        "untraceable-payment", "scam",
        r"\b(western\s*union|moneygram|bitcoin|usdt|crypto\s*wallet|gift\s*cards?)\b",
        "asks for payment through an untraceable channel",
    ),
    (
        "banking-details", "scam",
        r"\b(bank\s+(account\s+)?details?|iban|cvv|card\s+number|pin\s+code|"
        r"account\s+credentials?)\b",
        "requests banking or card details",
    ),
    (
        "credential-request", "scam",
        r"\b(send|share|give)\s+(me\s+)?(your\s+)?(password|login|otp|"
        r"verification\s+code|2fa\s+code)\b",
        "requests login credentials or a verification code",
    ),

    # ---- spam ----
    (
        "click-bait", "spam",
        r"\b(click|tap)\s+(here|this\s+link|the\s+link\s+below)\b",
        "uses click-bait link phrasing",
    ),
    (
        "earnings-claim", "spam",
        r"\b(earn|make)\b[^.!?\n]{0,25}\b\d[\d\s,.]*\s*"
        r"(\$|€|usd|eur|mad|dh|dirhams?)?\s*(per|a|/)\s*(day|week|hour|month)\b",
        "advertises guaranteed earnings",
    ),
    (
        "off-platform-contact", "spam",
        r"\b(whatsapp|telegram|signal|wechat)\b[^.!?\n]{0,40}(\+?\d[\d\s().-]{6,})",
        "pushes contact to a messaging app with a phone number",
    ),
    (
        "urgency-pressure", "spam",
        r"\b(limited\s+(slots?|places?|spots?)|apply\s+now\s*!{1,}|"
        r"only\s+\d+\s+(slots?|places?)\s+left|act\s+(now|fast))\b",
        "uses artificial urgency",
    ),
    (
        "no-requirements-paid", "spam",
        r"\bno\s+(experience|interview|cv|diploma)\s+(needed|required)\b",
        "claims no qualifications of any kind are needed",
    ),

    # ---- personal data exposure ----
    (
        "card-number", "personal_data",
        r"\b\d{4}[ -]?\d{4}[ -]?\d{4}[ -]?\d{4}\b",
        "contains something formatted like a payment card number",
    ),
    (
        "identity-document", "personal_data",
        r"\b(cin|cnie|national\s+id|passport\s+number|social\s+security\s+number|ssn)\b",
        "references an identity document number",
    ),

    # ---- unambiguous threats / abuse ----
    #
    # Only the forms that are threats in every context. Everything
    # subtler is the model's job.
    (
        "direct-threat", "violence",
        # The subject and the verb are often separated ("I will find you
        # and hurt you"), so a bounded gap is allowed. "beat" is
        # deliberately absent: "I will beat you" is ordinary competitive
        # speech and would cost more in false positives than it earns.
        r"\bi\s*(?:'?\s*m|am|will|'ll|gonna|going\s+to|want\s+to)\b[^.!?\n]{0,40}?"
        r"\b(kill|stab|shoot|hurt|harm)\s+(you|him|her|them)\b",
        "contains a direct threat of violence",
    ),
    (
        "targeted-abuse", "harassment",
        r"\b(kill|hang)\s+your\s*self\b|\byou\s+should\s+(just\s+)?die\b",
        "tells another person to harm themselves",
    ),
]

_COMPILED = [
    (rid, cat, re.compile(pat, re.IGNORECASE), reason)
    for rid, cat, pat, reason in _PATTERNS
]

_URL = re.compile(r"https?://|\bwww\.", re.IGNORECASE)
_REPEATED_CHAR = re.compile(r"(.)\1{7,}")
_LETTERS = re.compile(r"[A-Za-z]")


def _structural_hits(text: str) -> List[RuleHit]:
    """
    Shape-based checks a regex over words cannot express.

    Kept separate from _PATTERNS so each stays readable, and so the
    thresholds sit in one place where they can be argued about.
    """
    hits: List[RuleHit] = []

    if len(_URL.findall(text)) >= 4:
        hits.append(RuleHit("link-flood", "spam",
                            "contains an unusual number of links"))

    if _REPEATED_CHAR.search(text):
        hits.append(RuleHit("char-spam", "spam",
                            "contains long runs of repeated characters"))

    letters = _LETTERS.findall(text)
    # Short strings are excluded: "AI", "CI/CD", "PHP" are all-caps and
    # entirely normal. Shouting only means something over a paragraph.
    if len(letters) >= 60:
        upper = sum(1 for c in letters if c.isupper())
        if upper / len(letters) > 0.7:
            hits.append(RuleHit("shouting", "spam",
                                "is written almost entirely in capitals"))

    return hits


def scan_rules(text: str) -> List[RuleHit]:
    """
    Deterministic findings for this text. Empty list means the rule
    layer saw nothing — NOT that the text is safe.

    Deduplicated by rule id, so a post repeating the same trick five
    times produces one finding rather than five.
    """
    if not isinstance(text, str) or not text.strip():
        return []

    seen: dict = {}
    for rid, category, pattern, reason in _COMPILED:
        if rid not in seen and pattern.search(text):
            seen[rid] = RuleHit(rid, category, reason)
    for hit in _structural_hits(text):
        seen.setdefault(hit.rule, hit)
    return list(seen.values())


# ---------------------------------------------------------------- decision

class Verdict(NamedTuple):
    action: str
    categories: List[str]
    confidence: float
    reasons: List[str]
    rule_hits: List[str]
    review_required: bool
    degraded: bool


_MAX_REASONS = 6
_MAX_REASON_CHARS = 300


def clean_categories(raw: Iterable) -> List[str]:
    """
    Keep only labels from the closed vocabulary.

    The model is asked for these exact strings; anything else is
    discarded rather than passed through. An invented label has no
    severity, so accepting it would either crash a lookup or silently
    let the model define its own policy.
    """
    out: List[str] = []
    for item in raw or []:
        if not isinstance(item, str):
            continue
        label = item.strip().lower().replace("-", "_").replace(" ", "_")
        if label in SEVERITY and label != "safe" and label not in out:
            out.append(label)
    return out


def _clean_reasons(raw: Iterable) -> List[str]:
    """
    Model prose is untrusted output, not a free channel back to the
    caller. Truncate, cap the count, drop anything that isn't a string.
    """
    out: List[str] = []
    for item in raw or []:
        if not isinstance(item, str):
            continue
        text = " ".join(item.split())[:_MAX_REASON_CHARS]
        if text and text not in out:
            out.append(text)
        if len(out) >= _MAX_REASONS:
            break
    return out


def _confidence(decided: str, rule_cats: Set[str], model_cats: Set[str],
                n_rule_hits: int) -> float:
    """
    Confidence is computed, like every other number in this service. It
    reports AGREEMENT BETWEEN THE TWO LAYERS, and nothing more.

    It is not a probability and does not claim to be one. It exists so
    a UI can show a strong verdict differently from a marginal one, and
    so a reviewer can sort a queue.
    """
    if decided == "safe":
        # Both layers found nothing. Still not 1.0 — "no evidence" is
        # not "proof of absence".
        return 0.90
    both = decided in rule_cats and decided in model_cats
    if both:
        return 0.99 if n_rule_hits >= 2 else 0.95
    if decided in rule_cats:
        return 0.85            # deterministic, quotable evidence
    return 0.70                # model only: real, but unverifiable here


def decide(text: str,
           model_categories: Sequence = (),
           model_reasons: Sequence = (),
           degraded: bool = False) -> Verdict:
    """
    Combine the two layers into one action.

    `degraded=True` means the model layer never ran (Ollama down, bad
    output, batch entry missing). The rule findings are still valid —
    they are deterministic — so a rule-driven block stays a block. What
    is missing is the semantic check, which can only cause FALSE
    NEGATIVES. So the degraded case that needs a human is `allow`, not
    `block`, and that is what `review_required` marks.
    """
    hits = scan_rules(text)
    rule_cats = {h.category for h in hits}
    model_cats = set(clean_categories(model_categories))

    categories = sorted(rule_cats | model_cats,
                        key=lambda c: (-SEVERITY[c], c))

    if not categories:
        top, severity = "safe", 0
    else:
        top = categories[0]
        severity = SEVERITY[top]

    action = action_for(severity)

    reasons = [h.reason for h in hits] + _clean_reasons(model_reasons)
    reasons = reasons[:_MAX_REASONS]

    review_required = (
        top in _ALWAYS_REVIEW
        # A block nobody can point at evidence for. False positives on
        # block are the expensive kind — a real company loses a post.
        or (action == "block" and top not in rule_cats)
        # We only half-checked and let it through.
        or (degraded and action == "allow")
    )

    return Verdict(
        action=action,
        categories=categories or ["safe"],
        confidence=_confidence(top, rule_cats, model_cats, len(hits)),
        reasons=reasons,
        rule_hits=sorted(h.rule for h in hits),
        review_required=review_required,
        degraded=degraded,
    )


def explain(verdict: Verdict) -> str:
    """One-line log form, so any verdict can be reconstructed from logs."""
    return (
        f"action={verdict.action} categories={','.join(verdict.categories)} "
        f"confidence={verdict.confidence:.2f} rules={','.join(verdict.rule_hits) or '-'} "
        f"review={verdict.review_required} degraded={verdict.degraded}"
    )