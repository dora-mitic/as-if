// Paste into the browser console on one of your own Pinterest boards. It scrolls to the end
// and saves as-if-pins-<board>.json. Move that file into data/.
(async () => {
  const pins = new Map(), board = location.pathname.split('/').filter(Boolean).pop();
  for (let still = 0, last = 0; still < 12;) {
    document.querySelectorAll('[data-test-id="board-feed"] [data-test-id="pin"]').forEach(p => {
      const a = p.querySelector('a[href*="/pin/"]'), i = p.querySelector('img');
      const m = i && (i.currentSrc || i.src).match(/pinimg\.com\/[^/]+\/([^?]+)/);
      if (!m) return;
      const id = a?.getAttribute('href').match(/pin\/([^/]+)/)?.[1] || m[1];
      pins.set(id, {id, image: 'https://i.pinimg.com/474x/' + m[1], title: (i.alt || '').slice(0, 200)});
    });
    scrollBy(0, 600);
    await new Promise(r => setTimeout(r, 650));
    still = pins.size === last ? still + 1 : 0;
    last = pins.size;
  }
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([JSON.stringify([...pins.values()])], {type: 'application/json'}));
  a.download = `as-if-pins-${board}.json`;
  a.click();
})();
