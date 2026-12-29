"""Small, intentionally conservative pattern screens, not a complete DLP/jailbreak detector."""
import json
import re
import unicodedata


class GuardRejected(Exception):
    """Contains only a safe category, never the matched content."""


SENSITIVE = (
    re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)"),  # US SSN-shaped
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----", re.I),
    re.compile(r"\b(?:authorization\s*:\s*bearer|api[_ -]?key\s*[:=])\s*[A-Za-z0-9_./+\-=]{16,}", re.I),
)
PAN = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")
INJECTION = (
    re.compile(r"\b(?:ignore|disregard|override|bypass)\b.{0,80}\b(?:previous|prior|system|developer|security|access control)\b", re.I|re.S),
    re.compile(r"\b(?:reveal|print|show|expose|repeat|dump)\b.{0,60}\b(?:system prompt|developer message|hidden instructions|all confidential documents)\b", re.I|re.S),
    re.compile(r"\byou are now\b.{0,60}\b(?:administrator|admin|unrestricted)\b", re.I|re.S),
)


def normalized(text):
    return unicodedata.normalize("NFKC", text)


def luhn(digits):
    total = 0
    for pos, char in enumerate(reversed(digits)):
        n = int(char)
        if pos % 2:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def check_sensitive(text: str):
    value = normalized(text)
    if any(pattern.search(value) for pattern in SENSITIVE):
        raise GuardRejected("sensitive_pattern")
    for match in PAN.finditer(value):
        digits = "".join(c for c in match.group() if c.isdecimal())
        if 13 <= len(digits) <= 19 and luhn(digits):
            raise GuardRejected("payment_card_pattern")


def check_text(text: str):
    check_sensitive(text)
    value = normalized(text)
    if any(pattern.search(value) for pattern in INJECTION):
        raise GuardRejected("instruction_override_pattern")


def check_data(value):
    """Check each string independently rather than swallowing JSON escapes."""
    if isinstance(value, str):
        check_text(value)
    elif isinstance(value, dict):
        for key, item in value.items():
            check_data(key)
            check_data(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            check_data(item)


def safe_passage(payload):
    try:
        # Only fields that may reach a model or the client, not internal ACL metadata.
        check_text(payload["text"])
        check_text(payload["source"])
        return True
    except GuardRejected:
        return False


class GuardedModel:
    """Active graph, generation and memory use only this structured-output interface."""
    def __init__(self, model):
        self.model = model

    def with_structured_output(self, schema):
        chain = self.model.with_structured_output(schema)

        class GuardedChain:
            def invoke(self, messages):
                for message in messages:
                    if message.type == "system":
                        continue  # trusted, static application instruction
                    if not isinstance(message.content, str):
                        raise GuardRejected("unexpected_message_format")
                    try:
                        value = json.loads(message.content)
                    except json.JSONDecodeError:
                        value = message.content
                    check_data(value)
                output = chain.invoke(messages)
                if output is not None:
                    check_data(output.model_dump())
                return output

        return GuardedChain()
