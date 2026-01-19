import re
 
def clean_text(text: str) -> str:
    """
    Basic cleaning: normalize whitespace, remove excessive newlines,
    strip control characters, keep paragraphs intact.
    """
    # Remove weird control chars
    text = re.sub(r"[\x00-\x08\x0B\x0C\x0E-\x1F]", " ", text)
    # Collapse multiple newlines
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Normalize spaces
    text = re.sub(r"[ \t]{2,}", " ", text)
    # Strip leading/trailing spaces per line
    text = "\n".join(line.strip() for line in text.splitlines())
    return text.strip()