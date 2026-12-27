"""Load exported pins and shop items:  python -m taste.ingest

data/as-if-pins-<board>.json   [{id, image, title}]
data/as-if-items-<shop>.json   [{shop, id, title, url, image, price, composition, listing}]
"""
import json
from concurrent.futures import ThreadPoolExecutor

import httpx
import numpy as np

from . import rules, store, vision

IMAGES = store.DATA / "images"
VECTORS = store.DATA / "vectors.npz"
OFF_AT_FIRST = {"dresses"}  # boards that start switched off until their owner says otherwise


def name(key):
    return "".join(c if c.isalnum() else "_" for c in key) + ".jpg"


def fetch(job):
    key, url = job
    out = IMAGES / name(key)
    if out.exists():
        return key
    try:
        r = httpx.get(url, timeout=20, follow_redirects=True, headers={"User-Agent": "Mozilla/5.0"})
        if r.status_code == 200 and r.headers.get("content-type", "").startswith("image"):
            out.write_bytes(r.content)
            return key
    except httpx.HTTPError:
        pass


def load_vectors():
    if not VECTORS.exists():
        return {}
    with np.load(VECTORS) as f:
        return dict(zip(f["keys"].tolist(), f["x"]))


def softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def main():
    db = store.connect()
    IMAGES.mkdir(parents=True, exist_ok=True)
    pins, items = [], []
    for f in sorted(store.DATA.glob("as-if-pins-*.json")):
        board = f.stem.removeprefix("as-if-pins-")
        pins += [{**p, "board": board} for p in json.loads(f.read_text("utf8"))]
    for f in sorted(store.DATA.glob("as-if-items-*.json")):
        items += [{**i, "key": f"{i['shop']}:{i['id']}"} for i in json.loads(f.read_text("utf8")) if i["image"]]

    jobs = {"pin:" + p["id"]: p["image"] for p in pins} | {i["key"]: i["image"] for i in items}
    with ThreadPoolExecutor(6) as pool:
        ok = {k for k in pool.map(fetch, jobs.items()) if k}
    vectors = load_vectors()
    todo = sorted(ok - vectors.keys())
    print(f"{len(ok)} of {len(jobs)} images, {len(todo)} new to embed", flush=True)
    for i in range(0, len(todo), 64):
        part = todo[i:i + 64]
        vectors.update(zip(part, vision.embed_images([IMAGES / name(k) for k in part])))
        np.savez(VECTORS, keys=np.array(list(vectors)), x=np.stack(list(vectors.values())))
        print(f"  {min(i + 64, len(todo))}/{len(todo)}", flush=True)

    scale = float(vision.load()[0].logit_scale.exp())
    odd_text = vision.embed_texts(vision.ODD_PROMPTS)
    season_text = {s: vision.embed_texts(p) for s, p in vision.SEASON_PROMPTS.items()}
    season = dict(zip(vectors, vision.seasons(np.stack(list(vectors.values())), season_text)))
    for p in pins:
        if "pin:" + p["id"] not in vectors:
            continue
        chance = softmax(scale * vectors["pin:" + p["id"]][None] @ odd_text.T)[0]
        odd = float(chance[2:].sum())
        used = int(odd < 0.5 and p["board"] not in OFF_AT_FIRST)
        db.execute("""INSERT INTO pins(id,board,image,title,used,odd,season) VALUES(?,?,?,?,?,?,?)
            ON CONFLICT(id) DO UPDATE SET season=excluded.season""",
                   (p["id"], p["board"], p["image"], p["title"], used, odd, season["pin:" + p["id"]]))

        if not store.get_setting(db, "pins_confirmed", False):
            db.execute("UPDATE pins SET odd=?, used=MIN(used, ?) WHERE id=?", (odd, int(odd < 0.5), p["id"]))

    kinds = list(vision.KIND_PROMPTS)
    kind_text = vision.embed_texts(list(vision.KIND_PROMPTS.values()))
    flag_text = {f: vision.embed_texts(list(pair)) for f, pair in vision.FLAG_PROMPTS.items()}
    for i in items:
        if i["key"] not in vectors:
            continue
        v = vectors[i["key"]]
        kind = rules.kind_from_listing(i.get("listing")) or kinds[int((kind_text @ v).argmax())]
        flags = [f for f, t in flag_text.items()
                 if kind in ("top", "dress", "outerwear") and softmax(scale * v[None] @ t.T)[0, 0] > 0.8]
        if rules.all_polyester(i.get("composition")):
            flags.append("polyester")
        db.execute("""INSERT INTO items(key,shop,title,url,image,price,composition,kind,flags,season)
            VALUES(?,?,?,?,?,?,?,?,?,?) ON CONFLICT(key) DO UPDATE SET
            title=excluded.title, url=excluded.url, image=excluded.image, price=excluded.price,
            composition=excluded.composition, kind=excluded.kind, flags=excluded.flags, season=excluded.season""",
                   (i["key"], i["shop"], i["title"], i["url"], i["image"], i.get("price", ""),
                    i.get("composition", ""), kind, json.dumps(flags),
                    None if kind in ("bag", "accessory") else season[i["key"]]))
    known = [(r["key"], r["kind"]) for r in store.rows(db, "SELECT key, kind FROM items") if r["key"] in vectors]
    if known:
        ranks = vision.special(np.stack([vectors[k] for k, _ in known]), [kind for _, kind in known])
        db.executemany("UPDATE items SET special=? WHERE key=?", [(float(s), k) for s, (k, _) in zip(ranks, known)])
    db.commit()
    np.savez(store.DATA / "words.npz", words=np.array(vision.STYLE_WORDS),
             x=vision.embed_texts([f"clothes, {w}" for w in vision.STYLE_WORDS]))
    print("ready")


if __name__ == "__main__":
    main()
