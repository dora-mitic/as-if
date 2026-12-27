# As If

*Early work in progress. The name, like the idea of a computer that knows your wardrobe, comes from Clueless.

Every new season brings thousands of new clothes, and the few pieces that would make me go "ooh" get lost among them. This is for finding those, not for basics I could wear. I also can't fully explain my own style. So instead of filling in filters, I react to clothes one by one, and a model learns my taste from that.

## How it works

1. **Collect.** Small scripts in `collectors/` save the pins from my Pinterest boards and the products on a shop's category page.
2. **Check the pins.** I switch off everything that isn't my style. Drawings, toys, costumes and close-ups of faces or hair are switched off in advance.
3. **See.** [Marqo-FashionSigLIP](https://huggingface.co/Marqo/marqo-fashionSigLIP), an open model trained on fashion, turns each photo into a vector.
4. **Rate.** I answer what I would think in a shop, from "Omg, perfect, I'm taking it home" to "Ugh, as if". A note is optional.
5. **Balance.** Clothes are sorted into warm, cold and in-between weather, guessed from the photo, and I rate all three evenly.
6. **Learn.** Logistic regression on those vectors learns from the swipes. At first the confirmed pins help, and their weight fades as swipes come in.
7. **Explain.** The app shows which words separate what I like from what I don't, and how well it predicts swipes it has not seen.

Clothes made of 100% polyester are left out of the finds when the fabric is known. Possible mesh and printed writing are guessed from the photo and only lower the score.

## The model

There are two parts: a large model that already knows what clothes look like, and a small one that learns only my taste.

**Embeddings.** [Marqo-FashionSigLIP](https://huggingface.co/Marqo/marqo-fashionSigLIP) turns each photo into an embedding, a vector of 768 numbers that describes what the item looks like. Similar clothes get vectors that point in similar directions, so cosine similarity tells how alike two items are. This model is used as it is, it is not trained further here.

The same model also turns words into vectors in the same space. That is how the app compares a photo with descriptions such as "warm winter clothes" or "lace" without any labelled examples. These are guesses, and some are wrong.

**Learning from the answers.** Logistic regression looks for the direction in that space which separates what I like from what I don't, and gives every new item a score from 0 to 1. It is small enough to learn from a few dozen answers and to retrain after each one, on an ordinary processor.

Each answer has a value, chosen by hand:

| Answer | Value |
|---|---|
| Omg, perfect, I'm taking it home | 1.0 |
| Gorgeous, but I couldn't pull it off | 0.9 |
| Ooh, I'd try this on | 0.8 |
| Eh, I'd walk past it | 0.0 |
| Ugh, as if | 0.0 |

Walking past something is a full no on purpose. If "eh, I could wear it" counted as half a yes, the app would recommend average clothes. "Not clothing" is left out of the learning completely. A second small model sorts the pieces I love into every day, feeling fancy and couldn't pull off.

**No plain clothes.** The embedding of each photo is compared with descriptions of plain and of unusual clothes. The plainer half of each kind is never shown, and neither are basics such as T-shirts and leggings, however well they fit. This decides only what is left out. On my first 74 answers it was no better than guessing at telling what I like, while closeness to my pins put a liked piece above a disliked one about 72% of the time.

**The starting guess.** Before there are any answers, an item scores higher the closer it is to its 5 nearest confirmed pins, compared only with items for the same weather. After *n* answers the learned score has a weight of *n* / (*n* + 30), so at 30 answers the pins and the answers count equally. The weight stops at 0.6, because the pins stay the clearest example of what I love. How unusual a piece is makes up a quarter of the final score. Pins are never mixed in as training examples, because the model would then learn to tell Pinterest photos from shop photos.

**Checking it.** With 5-fold cross-validation, the app measures how often an item I liked scores above one I didn't, on answers the model has not seen (ROC AUC). Guessing gives 50%.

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
