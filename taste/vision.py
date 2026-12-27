"""Turns photos into vectors with an open fashion model, and compares them with descriptions in words."""
from functools import lru_cache

import numpy as np

MODEL = "hf-hub:Marqo/marqo-fashionSigLIP"

KIND_PROMPTS = {
    "top": "a top, shirt or jumper", "bottom": "trousers, jeans or a skirt", "dress": "a dress",
    "outerwear": "a coat or jacket", "shoes": "a pair of shoes or boots", "bag": "a handbag",
    "accessory": "jewellery, a belt, a scarf or a hat",
}
NOUNS = {"top": "top", "bottom": "trousers or skirt", "dress": "dress", "outerwear": "jacket or coat",
         "shoes": "shoes", "bag": "bag", "accessory": "accessory"}
SPECIAL = ["a unique statement {} with unusual details", "a chic designer {} worth saving on a moodboard",
           "a fun vintage {} with character"]
PLAIN = ["a plain basic {}", "a simple everyday {} without any details", "a boring ordinary {}"]
SEASON_PROMPTS = {
    "warm": ["light summer clothes for hot weather", "a sleeveless top, shorts or a sundress", "open sandals"],
    "between": ["light layers for spring or autumn", "a long-sleeved top, jeans or a light jacket",
                "closed shoes such as loafers or trainers"],
    "cold": ["warm winter clothes for cold weather", "a thick wool jumper or a padded coat", "warm winter boots"],
}
FLAG_PROMPTS = {
    "mesh": ("a garment made of sheer mesh fabric", "a garment made of opaque fabric"),
    "text": ("a shirt with words or a slogan printed on it", "a plain shirt without any writing"),
}
ODD_PROMPTS = ["a photo of real clothes, shoes or a bag", "a person wearing an everyday outfit",
               "a drawing or fashion illustration", "a cartoon or video game character", "a doll or a toy",
               "a historical costume or a ball gown",
               "a close-up portrait of a face", "a hairstyle", "makeup or painted nails"]
STYLE_WORDS = [
    "lace", "ruffles", "florals", "stripes", "checks", "polka dots", "animal print", "leather", "suede", "denim",
    "knitwear", "satin", "velvet", "corduroy", "linen", "embroidery", "buttons", "buckles", "bows", "sequins",
    "fitted", "oversized", "cropped", "flared", "straight cut", "high neck", "off the shoulder", "halter neck",
    "puff sleeves", "long sleeves", "pleats", "asymmetric", "minimalist", "vintage", "romantic", "bohemian",
    "sporty", "elegant", "black", "white", "red", "burgundy", "pink", "blue", "green", "brown", "beige", "grey",
    "yellow", "purple",
]


@lru_cache(1)
def load():
    import open_clip
    import torch
    model, _, prep = open_clip.create_model_and_transforms(MODEL)
    return model.eval(), prep, open_clip.get_tokenizer(MODEL), torch


def unit(x):
    return x / np.clip(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9, None)


def special(vectors, kinds):
    """0 for the plainest piece of its kind in the shop, 1 for the most unusual one."""
    kinds, out = np.asarray(kinds), np.full(len(vectors), 0.5)
    for kind in set(kinds.tolist()):
        here = kinds == kind
        words = [embed_texts([p.format(NOUNS[kind]) for p in side]).mean(axis=0) for side in (SPECIAL, PLAIN)]
        match = vectors[here] @ (words[0] - words[1])
        if here.sum() > 1:
            out[here] = match.argsort().argsort() / (here.sum() - 1)
    return out


def seasons(vectors, prompts):
    """warm, between or cold for each photo, by its best matching description."""
    match = np.stack([(vectors @ p.T).max(axis=1) for p in prompts.values()], axis=1)
    names = list(prompts)
    return [names[i] for i in match.argmax(axis=1)]


def embed_images(paths, batch=16):
    from PIL import Image
    model, prep, _, torch = load()
    out = []
    for i in range(0, len(paths), batch):
        x = torch.stack([prep(Image.open(p).convert("RGB")) for p in paths[i:i + batch]])
        with torch.inference_mode():
            out.append(model.encode_image(x).float().numpy())
    return unit(np.concatenate(out)).astype("float32")


def embed_texts(texts):
    model, _, tok, torch = load()
    with torch.inference_mode():
        return unit(model.encode_text(tok(texts)).float().numpy()).astype("float32")
