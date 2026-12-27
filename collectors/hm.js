// Paste into the browser console on an H&M category page, for example
// https://www2.hm.com/en_ie/ladies/shop-by-product/skirts.html
// It reads the products that page already holds and saves as-if-items-hm-<category>.json.
// Fabric is only on the separate product pages, so it stays empty here.
(async () => {
  // Fetched again because the site changes category without reloading, which leaves old data in the page.
  const html = await (await fetch(location.pathname)).text();
  const data = JSON.parse(new DOMParser().parseFromString(html, 'text/html').getElementById('__NEXT_DATA__').textContent)
    .props.pageProps.plpProps.productListingSectionProps.productListingData;
  const raw = Object.fromEntries(data.rawProductList.map(p => [p.id, p]));
  const listing = location.pathname.split('/').pop().replace('.html', '');
  const items = data.hits.map(p => ({
    shop: 'H&M', id: p.articleCode, title: p.title, url: location.origin + p.pdpUrl,
    image: (p.imageProductSrc || '').split('?')[0], listing,
    price: raw[p.articleCode]?.prices?.[0]?.formattedPrice || p.regularPrice || '', composition: '',
  }));
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([JSON.stringify(items)], {type: 'application/json'}));
  a.download = `as-if-items-hm-${listing}.json`;
  a.click();
})();
