"""Hard facts read from the product text, as opposed to guesses made from the photo."""
import re

KINDS = {
    "dress": "dress", "skirt": "bottom", "trouser": "bottom", "jean": "bottom", "short": "bottom",
    "shoe": "shoes", "boot": "shoes", "bag": "bag", "accessor": "accessory", "jacket": "outerwear",
    "coat": "outerwear", "cardigan": "top", "jumper": "top", "shirt": "top", "blouse": "top", "top": "top",
}


def kind_from_listing(listing):
    text = (listing or "").lower()
    return next((kind for word, kind in KINDS.items() if word in text), None)


def outer_part(composition):
    """Linings are often polyester even in good clothes, so they do not count."""
    parts = [p for p in re.split(r";|\n", composition or "") if p.strip()]
    outer = [p for p in parts if not re.search(r"lining|padding|filling|pocket", p, re.I)]
    return outer or parts


def all_polyester(composition):
    parts = outer_part(composition)
    return bool(parts) and all(re.search(r"polyester\s*100\s*%|100\s*%\s*(recycled\s+)?polyester", p, re.I)
                               for p in parts)
