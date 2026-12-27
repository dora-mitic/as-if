"""The local app:  python app.py  ->  http://localhost:8017"""
import json
import random
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from taste import ingest, model, store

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
    value: float = Field(ge=0, le=1)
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
    r = [x for x in store.rows(db, "SELECT * FROM ratings ORDER BY at") if x["key"] in V]
    return stack([x["key"] for x in r]), [x["value"] for x in r]


def ranked(kind=""):
    items = [i for i in store.rows(db, "SELECT * FROM items WHERE key NOT IN (SELECT key FROM ratings)")
             if i["key"] in V]
    s = model.score(stack([i["key"] for i in items]), stack(confirmed_pins()), *rated())
    for i, v in zip(items, s):
        i["flags"] = json.loads(i["flags"])
        # An avoided fabric is certain, mesh and writing are guesses from the photo, so they cost less.
        i["score"] = float(v) * (0.3 if "polyester" in i["flags"] else 0.6 if i["flags"] else 1)
    return sorted((i for i in items if not kind or i["kind"] == kind), key=lambda i: -i["score"])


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
def next_card(kind: str = "", skip: str = ""):
    """A third best guesses, a third the ones it is least sure of, a third at random."""
    left = [i for i in ranked(kind) if i["key"] != skip]
    count = db.execute("SELECT COUNT(*) FROM ratings").fetchone()[0]
    if not left:
        return {"item": None, "count": count}
    turn = count % 3
    pick = left[0] if turn == 0 else min(left, key=lambda i: abs(i["score"] - 0.5)) if turn == 1 \
        else random.choice(left)
    return {"item": pick, "count": count, "left": len(left)}


@app.post("/api/rate")
def rate(r: Rating):
    if not db.execute("SELECT 1 FROM items WHERE key=?", (r.key,)).fetchone():
        raise HTTPException(404)
    db.execute("INSERT OR REPLACE INTO ratings(key,value,note) VALUES(?,?,?)", (r.key, r.value, r.note.strip()))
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
            "pins": store.rows(db, "SELECT id,board,title,used,odd FROM pins ORDER BY board DESC, odd DESC")}


@app.post("/api/pins")
def use_pins(p: PinUse):
    db.executemany("UPDATE pins SET used=? WHERE id=?", [(int(p.used), i) for i in p.ids])
    db.commit()
    return {"ok": True}


@app.post("/api/pins/confirm")
def confirm():
    store.set_setting(db, "pins_confirmed", True)
    return {"ok": True}


@app.get("/api/finds")
def finds(kind: str = ""):
    return [i for i in ranked(kind) if "polyester" not in i["flags"]][:40]


@app.get("/api/taste")
def taste():
    x, y = rated()
    words = model.style_words(x, y, WORDS[1], WORDS[0]) if WORDS and len(y) else None
    return {"yes": y.count(1), "kind_of": y.count(0.5), "no": y.count(0), "words": words,
            "held_out": model.held_out(x, y) if len(y) else None,
            "pins": len(confirmed_pins()),
            "notes": store.rows(db, """SELECT r.key, r.value, r.note, i.title FROM ratings r JOIN items i USING(key)
                                       WHERE r.note<>'' ORDER BY r.at DESC""")}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8017)
