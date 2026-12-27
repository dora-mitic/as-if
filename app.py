"""The local app:  python app.py  ->  http://localhost:8017"""
import json
import random
from collections import Counter
from contextlib import asynccontextmanager
from typing import Literal

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from taste import ingest, model, rules, store

ROOT = store.DATA.parent
db = store.connect()
V, WORDS = {}, None


@asynccontextmanager
async def start(_):
    global WORDS
    V.update(ingest.load_vectors())
    f = store.DATA / "words.npz"
    if f.exists():
        with np.load(f) as w:
            WORDS = (w["words"].tolist(), w["x"])
    yield


app = FastAPI(lifespan=start)


class Rating(BaseModel):
    key: str
    choice: Literal["home", "try", "dream", "pass", "no", "not_clothing"]
    fancy: bool = False
    note: str = Field("", max_length=2000)


class Key(BaseModel):
    key: str


class PinUse(BaseModel):
    ids: list[str]
    used: bool


def stack(keys):
    return np.stack([V[k] for k in keys]) if keys else np.zeros((0, 768), "float32")


def confirmed_pins():
    if not store.get_setting(db, "pins_confirmed", False):
        return []
    return [k for r in store.rows(db, "SELECT id FROM pins WHERE used=1") if (k := "pin:" + r["id"]) in V]


def rated():
    r = [x for x in store.rows(db, "SELECT * FROM ratings WHERE choice IS NOT NULL ORDER BY at")
         if x["choice"] in model.CHOICES and x["key"] in V]
    return stack([x["key"] for x in r]), [x["choice"] for x in r], [x["fancy"] == "1" for x in r]


def fits(item, kind, season):
    """Bags and accessories have no season, so they fit every one."""
    return (not kind or item["kind"] == kind) and (not season or item["season"] in (season, None))


def ranked(kind="", season="", occasion=""):
    """Unrated pieces that are not plain, best first."""
    items = [i for i in store.rows(db, """SELECT items.* FROM items LEFT JOIN ratings USING(key)
                                          WHERE choice IS NULL""")
             if i["key"] in V and not rules.is_plain(i["title"], i["special"] or 0)]
    x, choices, fancy = rated()
    vectors = stack([i["key"] for i in items])
    s = model.score(vectors, stack(confirmed_pins()), x, [model.CHOICES[c] for c in choices],
                    [i["season"] for i in items])
    if occasion:
        s = s * model.occasion(vectors, x, choices, fancy, occasion)
    for i, v in zip(items, s):
        i["flags"] = json.loads(i["flags"])
        # An avoided fabric is certain, mesh and writing are guesses from the photo, so they cost less.
        i["score"] = (0.75 * float(v) + 0.25 * i["special"]) * (
            0.3 if "polyester" in i["flags"] else 0.6 if i["flags"] else 1)
    return sorted((i for i in items if fits(i, kind, season)), key=lambda i: -i["score"])


@app.get("/")
def page():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/image/{key:path}")
def image(key: str):
    f = ingest.IMAGES / ingest.name(key)
    if not f.exists():
        raise HTTPException(404)
    return FileResponse(f, headers={"Cache-Control": "max-age=86400"})


@app.get("/api/next")
def next_card(kind: str = "", season: str = ""):
    """A third best guesses, a third the ones it is least sure of, a third at random.

    Without a season chosen, it asks about the season rated least so far.
    """
    left = ranked(kind, season)
    count = db.execute("SELECT COUNT(*) FROM ratings WHERE choice IS NOT NULL").fetchone()[0]
    if not left:
        return {"item": None, "count": count}
    total = len(left)
    again = {r["key"] for r in store.rows(db, "SELECT key FROM ratings WHERE choice IS NULL")}
    if first := [i for i in left if i["key"] in again]:
        return {"item": first[0], "count": count, "left": total}
    if not season:
        done = Counter(r["season"] for r in store.rows(db, "SELECT season FROM ratings JOIN items USING(key)"))
        rarest = min({i["season"] for i in left}, key=lambda s: (done[s], str(s)))
        left = [i for i in left if i["season"] == rarest]
    turn = count % 3
    pick = left[0] if turn == 0 else min(left, key=lambda i: abs(i["score"] - 0.5)) if turn == 1 \
        else random.choice(left)
    return {"item": pick, "count": count, "left": total}


@app.post("/api/rate")
def rate(r: Rating):
    if not db.execute("SELECT 1 FROM items WHERE key=?", (r.key,)).fetchone():
        raise HTTPException(404)
    db.execute("INSERT OR REPLACE INTO ratings(key,value,choice,fancy,note) VALUES(?,?,?,?,?)",
               (r.key, model.CHOICES.get(r.choice), r.choice, "1" if r.fancy else None, r.note.strip()))
    db.commit()
    return {"ok": True}


@app.post("/api/undo")
def undo(k: Key):
    db.execute("DELETE FROM ratings WHERE key=?", (k.key,))
    db.commit()
    return {"ok": True}


@app.get("/api/pins")
def pins():
    return {"confirmed": store.get_setting(db, "pins_confirmed", False),
            "pins": store.rows(db, "SELECT id,board,title,used,odd,season FROM pins WHERE rejected IS NULL ORDER BY board DESC, odd DESC")}


@app.post("/api/pins")
def use_pins(p: PinUse):
    db.executemany("UPDATE pins SET used=? WHERE id=?", [(int(p.used), i) for i in p.ids])
    db.commit()
    return {"ok": True}


@app.post("/api/pins/reject")
def reject_pin(k: Key):
    """Not clothing at all: gone from the page, and never counted as a dislike."""
    db.execute("UPDATE pins SET used=0, rejected='1' WHERE id=?", (k.key,))
    db.commit()
    return {"ok": True}


@app.post("/api/pins/confirm")
def confirm():
    store.set_setting(db, "pins_confirmed", True)
    return {"ok": True}


@app.get("/api/finds")
def finds(kind: str = "", season: str = "", occasion: Literal["", "everyday", "fancy", "dream"] = ""):
    _, choices, fancy = rated()
    if occasion == "dream" and "dream" not in choices or occasion == "fancy" and not any(fancy):
        return []
    return [i for i in ranked(kind, season, occasion) if "polyester" not in i["flags"]][:24]


@app.get("/api/taste")
def taste():
    x, choices, _ = rated()
    y = [model.CHOICES[c] for c in choices]
    words = model.style_words(x, y, WORDS[1], WORDS[0]) if WORDS and len(y) else None
    return {"choices": Counter(choices), "words": words,
            "held_out": model.held_out(x, y) if len(y) else None,
            "pins": len(confirmed_pins()),
            "seasons": {t: {r["season"]: r["n"] for r in store.rows(db, q)} for t, q in {
                "pins": "SELECT season, COUNT(*) n FROM pins WHERE used=1 GROUP BY season",
                "clothes": "SELECT season, COUNT(*) n FROM items WHERE season IS NOT NULL GROUP BY season"}.items()},
            "notes": store.rows(db, """SELECT r.key, r.choice, r.note, i.title FROM ratings r JOIN items i USING(key)
                                       WHERE r.note<>'' ORDER BY r.at DESC""")}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8017)
