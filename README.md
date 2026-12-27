# As If

*Early work in progress. The name, like the idea of a computer that knows your wardrobe, comes from Clueless.

Every new season brings thousands of new clothes, and the few pieces I would love get lost among them. I also can't fully explain my own style. So instead of filling in filters, I swipe yes, no or kind of, and a model learns my taste from that.

## How it works

1. **Collect.** Small scripts in `collectors/` save the pins from my Pinterest boards and the products on a shop's category page.
2. **Check the pins.** I switch off everything that isn't my style. Drawings, toys and costumes are switched off in advance.
3. **See.** [Marqo-FashionSigLIP](https://huggingface.co/Marqo/marqo-fashionSigLIP), an open model trained on fashion, turns each photo into a vector.
4. **Swipe.** Yes, no or kind of, with a note only if I know the reason.
5. **Learn.** Logistic regression on those vectors learns from the swipes. At first the confirmed pins help, and their weight fades as swipes come in.
6. **Explain.** The app shows which words separate my yes from my no, and how well it predicts swipes it has not seen.

Clothes made of 100% polyester are left out of the finds when the fabric is known. Possible mesh and printed writing are guessed from the photo and only lower the score.

## Run it

Needs Python 3.12. No graphics card needed.

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m taste.ingest
python app.py
```

`taste.ingest` reads the exported files from `data/` and downloads the model the first time. Then open http://localhost:8017.

Tests: `python -m pytest`

## Privacy and shops

Pins, ratings, notes and the learned taste stay in `data/` on your own computer, and git ignores that folder.

The scripts read pages you opened yourself. They don't get around bot protection, and they should stop when a shop refuses. Check each shop's terms before using them.

| Shop | Status |
|---|---|
| H&M | category pages work, fabric is known only for some items |
| Zara, Bershka | planned |
| Vinted | its [robots.txt](https://www.vinted.com/robots.txt) forbids training models on its listings, so they can't be used for swiping. Open question |
