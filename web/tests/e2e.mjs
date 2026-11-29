// End-to-end check in a real Chrome. Needs the site on :8000 and the API on :8080 with ALLOWED_ORIGINS=http://localhost:8000 (make site, make api).
// Covers: the Indonesian interface, the price layers, the legend that isolates a tier, kecamatan search, address search (the geocoder is mocked and
// must be called once per query thanks to the cache), the H3 view, placing a pin, an estimate, both refusals, and a phone.
// Usage: node tests/e2e.mjs [screenshot-folder]
import assert from "node:assert/strict";
import puppeteer from "puppeteer-core";

const CHROME = process.env.CHROME || "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
const SITE = process.env.SITE || "http://localhost:8000/?api=http://localhost:8080";
const shots = process.argv[2];
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

const browser = await puppeteer.launch({ executablePath: CHROME, headless: true, args: ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--window-size=1400,900"] });
const problems = [], geocoderCalls = [], hostScripts = [];

async function open(viewport) {
  const page = await browser.newPage();
  await page.setViewport(viewport);
  page.on("pageerror", (e) => { problems.push(`pageerror: ${e.message}`); console.error(`pageerror: ${e.message}`); });
  page.on("console", (m) => { if (m.type() === "error" && !/GL Driver|WebGL|ReadPixels|status of 422/.test(m.text())) problems.push(`console: ${m.text()}`); }); // the 422 is the refusal this test provokes
  page.on("requestfailed", (r) => { if (r.failure()?.errorText !== "net::ERR_ABORTED") problems.push(`request failed: ${r.url()} (${r.failure()?.errorText})`); }); // the map cancels tile downloads when the view jumps
  await page.setRequestInterception(true);
  page.on("request", (req) => {
    // the host's own badge script (Netlify Free injects it into every page; our CSP blocks its inline parts): not our code, so it is skipped and counted
    if (new URL(req.url()).pathname.startsWith("/.netlify/scripts/")) { hostScripts.push(req.url()); return req.abort("aborted"); }
    if (req.url().startsWith("https://nominatim.openstreetmap.org/")) {
      geocoderCalls.push(req.url());
      return req.respond({ status: 200, contentType: "application/json", headers: { "access-control-allow-origin": "*" },
        body: JSON.stringify([{ lat: "-6.1944", lon: "106.8229", display_name: "Plaza Indonesia, Jalan M.H. Thamrin, Menteng, Jakarta Pusat, DKI Jakarta" },
                              { lat: "-7.25", lon: "112.75", display_name: "Plaza Surabaya, Jawa Timur" }]) });
    }
    req.continue();
  });
  await page.goto(SITE, { waitUntil: "networkidle2", timeout: 60000 });
  await page.waitForFunction(() => document.querySelectorAll("#legend .seg").length === 7, { timeout: 30000 });
  await sleep(4000);
  return page;
}
const shot = async (page, name) => shots && page.screenshot({ path: `${shots}/${name}.png` });
const text = (page, selector) => page.$eval(selector, (n) => n.textContent);

const page = await open({ width: 1400, height: 900 });

// the interface is in Indonesian
assert.equal(await page.evaluate(() => document.documentElement.lang), "id");
const visible = await page.evaluate(() => document.body.innerText);
for (const english of ["Estimate", "Likely", "asking", "Search", "Hover", "Kecamatan:"]) assert.ok(!visible.includes(english), `English text on the page: ${english}`);
assert.match(visible, /Coba Perkiraan Harga/);
for (const formal of [" Anda", "saya", "Silakan", "diminta penjual"]) assert.ok(!visible.includes(formal), `formal wording: ${formal}`);
assert.ok(!visible.includes("Harga Rumah Jabodetabek"), "the old title box is gone");

// first visit: the welcome card explains the map and offers two ways in
assert.equal(await page.$eval("#welcome", (n) => !n.hidden), true);
assert.match(await text(page, "#welcome"), /Berapa harga rumah di sekitarmu\?/);
await shot(page, "0-welcome");
await page.click("#welcome-map");
assert.equal(await page.$eval("#welcome", (n) => n.hidden), true);
await page.click("#help");
assert.equal(await page.$eval("#welcome", (n) => n.hidden), false, "the Panduan button brings the guide back");
await page.click("#welcome-close");

// the About panel has its own button and is not inside the estimate form
await page.click("#open-about");
assert.equal(await page.$eval("#about", (n) => n.hidden), false);
assert.match(await text(page, "#about"), /Tentang peta dan perkiraan ini/);
assert.match(await text(page, "#about"), /iklan rumah dijual/);
assert.match(await text(page, "#about"), /data per \d{1,2} \w+ 20\d\d\./, "the about text says when the data is from");
assert.equal(await page.$eval("#estimate #about, #estimate .about", (n) => !!n).catch(() => false), false, "the estimate panel no longer holds the about text");
await shot(page, "0b-about");
await page.click("#open-estimate");
assert.equal(await page.$eval("#about", (n) => n.hidden), true, "opening the estimate closes the About panel");
await page.click("#close-estimate");

// price layers and the legend
const layers = await page.evaluate(() => { const f = window.__map.queryRenderedFeatures({ layers: ["kecamatan-fill"] }); return { rendered: f.length, withPrice: f.filter((x) => x.properties.cls >= 0).length }; });
assert.ok(layers.rendered > 100 && layers.withPrice > 100, JSON.stringify(layers));
const legend = await page.$$eval("#legend .seg", (s) => s.map((b) => b.title));
assert.equal(legend.length, 7);
assert.match(legend[0], /^di bawah 4,5 juta per m²: \d+ kecamatan$/);
await shot(page, "1-map");

// pointing at a tier isolates it; leaving restores
await page.hover("#legend .seg:nth-child(7)");
await sleep(400);
assert.match(await page.evaluate(() => JSON.stringify(window.__map.getPaintProperty("kecamatan-fill", "fill-opacity"))), /0\.1/);
await shot(page, "2-isolate");
await page.mouse.move(700, 450);
await sleep(300);
assert.doesNotMatch(await page.evaluate(() => JSON.stringify(window.__map.getPaintProperty("kecamatan-fill", "fill-opacity"))), /"==",\["get","cls"\],6/);

// kecamatan search while typing
await page.type("#q", "kebayoran");
await page.waitForSelector('#suggestions li[role="option"]');
const options = await page.$$eval('#suggestions li[role="option"]', (li) => li.map((n) => n.textContent));
assert.ok(options.some((o) => o.startsWith("Kebayoran Baru")), `suggestions: ${options}`);
assert.equal(geocoderCalls.length, 0, "typing must not call the geocoder");
await page.click('#suggestions li[role="option"]');
await page.waitForFunction(() => !document.getElementById("area").hidden);
assert.match(await text(page, "#area"), /Kebayoran Baru[\s\S]*Rp \d+[,\d]* juta/);
await sleep(1500);
await shot(page, "3-area");

// address search: only on Enter, once per query, cached
await page.$eval("#q", (i) => { i.value = ""; });
await page.type("#q", "plaza indonesia");
assert.equal(geocoderCalls.length, 0, "typing must not call the geocoder");
await page.keyboard.press("Enter");
await page.waitForFunction(() => [...document.querySelectorAll('#suggestions li[role="option"]')].some((li) => li.textContent.startsWith("Plaza Indonesia")), { timeout: 15000 });
assert.equal(geocoderCalls.length, 1);
assert.equal(await page.$$eval('#suggestions li[role="option"]', (li) => li.length), 1, "a place outside Jabodetabek must be filtered out");
await page.keyboard.press("Enter"); await page.keyboard.press("Enter"); // resubmitting the same query uses the cache
await sleep(1500);
assert.equal(geocoderCalls.length, 1, "the same query must not call the geocoder again");
await page.click('#suggestions li[role="option"]');
await page.waitForFunction(() => Math.abs(Number(document.getElementById("lat").value) + 6.1944) < 0.001);
await page.waitForFunction(() => /Menteng/.test(document.getElementById("area").textContent), { timeout: 20000 });

// ranking panel: filter by city, sort, click a row to fly there
await page.click("#open-rank");
await page.waitForSelector("#rank:not([hidden])");
const all = await page.$$eval("#rank-list .rank-row", (r) => r.length);
assert.ok(all > 100, `ranked areas: ${all}`);
const cityOptions = await page.$$eval("#rank-city option", (o) => o.map((n) => n.value).filter(Boolean));
assert.ok(cityOptions.length >= 10, `cities: ${cityOptions.length}`);
await page.select("#rank-city", cityOptions.find((c) => /Bekasi/.test(c)));
const bekasi = await page.$$eval("#rank-list .rank-row .val", (v) => v.map((n) => parseFloat(n.textContent.replace(",", "."))));
assert.ok(bekasi.length > 3 && bekasi.length < all && bekasi.every((v, i) => i === 0 || v <= bekasi[i - 1]), `filtered, high to low: ${bekasi}`);
await page.click('#rank-sort [data-sort="asc"]');
const asc = await page.$$eval("#rank-list .rank-row .val", (v) => v.map((n) => parseFloat(n.textContent.replace(",", "."))));
assert.ok(asc.every((v, i) => i === 0 || v >= asc[i - 1]), `low to high: ${asc}`);
await shot(page, "3b-rank");
const firstName = await page.$eval("#rank-list .rank-row b", (n) => n.textContent);
// compare: pick two areas, read the table, a land size gives rough totals
await page.click("#rank-list .rank-item:nth-child(1) .pick");
await page.click("#rank-list .rank-item:nth-child(2) .pick");
assert.equal(await text(page, "#compare-count"), "2");
await page.click('#rank-tabs [data-tab="compare"]');
assert.equal(await page.$$eval(".cmp-col", (n) => n.length), 2);
assert.match(await text(page, ".cmp-verdict"), /paling murah, sekitar \d+% di bawah|hampir sama/); // the two cheapest Bekasi areas can tie
await page.type(".cmp-land input", "100");
assert.match(await text(page, ".cmp-total"), /Tanah 100 m² sekitar Rp/);
await shot(page, "3c-compare");
await page.click('#rank-tabs [data-tab="rank"]');
await page.click("#rank-list .rank-row");
await page.waitForFunction((n) => document.getElementById("area").textContent.includes(n), {}, firstName);
await page.click("#close-rank");

// budget: a typed budget and land size light up the areas that fit and list them; a bare number asks for a unit; clearing restores the map
await page.click("#open-rank");
await page.click('#rank-tabs [data-tab="budget"]');
assert.equal(await page.$eval("#budget-amount", (i) => i.inputMode), "text", "the budget box needs letters on a phone");
await page.type("#budget-amount", "4500");
await page.click("#budget-view .primary");
assert.match(await text(page, "#budget-view .ask-out"), /satuan/);
await page.$eval("#budget-amount", (i) => { i.value = ""; });
await page.type("#budget-amount", "1,5 miliar");
await page.click("#budget-view .primary");
await page.waitForSelector("#budget-chip:not([hidden])");
assert.match(await text(page, "#budget-view .cmp-verdict"), /\d+ daerah cukup, \d+ mungkin, \d+ di luar budget/);
assert.ok(await page.$$eval("#budget-view .rank-row", (r) => r.length) > 5, "areas fit a 1,5 billion budget on 100 m²");
assert.match(await page.evaluate(() => JSON.stringify(window.__map.getPaintProperty("kecamatan-fill", "fill-opacity"))), /"p25"/, "the map reads the budget");
await page.evaluate(() => window.__map.jumpTo({ center: [106.85, -6.37], zoom: 9.3 }));
await sleep(1200);
await shot(page, "3f-budget");
await page.click("#budget-clear");
assert.equal(await page.$eval("#budget-chip", (n) => n.hidden), true);
assert.doesNotMatch(await page.evaluate(() => JSON.stringify(window.__map.getPaintProperty("kecamatan-fill", "fill-opacity"))), /"p25"/);
await page.click("#close-rank");

// layers to consider: stations, rivers; hovering a station names it, tapping it does not move the pin
await page.click("#layers .title");
assert.equal(await page.$eval("#layers a.link", (a) => a.rel + " " + new URL(a.href).host), "noopener noreferrer inarisk.bnpb.go.id", "flood: a link out, not a copy of the data");
// a facility layer must draw at the zoom the map opens at (it once only appeared from zoom 9.5, so switching it on showed nothing)
await page.click('#layers input[data-layer="mall"]');
await page.waitForFunction(() => window.__map.queryRenderedFeatures({ layers: ["lyr-mall-mall"] }).length > 20, { timeout: 30000 });
await page.click('#layers input[data-layer="mall"]');
await page.evaluate(() => window.__map.jumpTo({ center: [106.82, -6.2], zoom: 11.5 }));
await page.click('#layers input[data-layer="stations"]');
await page.click('#layers input[data-layer="rivers"]');
await page.waitForFunction(() => window.__map.queryRenderedFeatures({ layers: ["lyr-stations-stations"] }).length > 5 && window.__map.queryRenderedFeatures({ layers: ["lyr-rivers-rivers"] }).length > 3, { timeout: 30000 });
await shot(page, "3d-layers");
const station = await page.evaluate(() => { // one in the clear middle of the screen, not under a card or the search bar
  const pick = window.__map.queryRenderedFeatures({ layers: ["lyr-stations-stations"] }).map((f) => ({ p: window.__map.project(f.geometry.coordinates), name: f.properties.name }))
    .find(({ p }) => p.x > 420 && p.x < 900 && p.y > 150 && p.y < 650);
  return pick && { x: pick.p.x, y: pick.p.y, name: pick.name };
});
assert.ok(station, "a station in the open part of the map");
const pinBefore = await page.evaluate(() => JSON.stringify(window.__state.point));
const mapBox = await (await page.$("#map")).boundingBox();
await page.mouse.move(mapBox.x + station.x, mapBox.y + station.y);
await page.waitForSelector(".maplibregl-popup.tip");
assert.match(await text(page, ".maplibregl-popup.tip"), /Stasiun/);
await page.mouse.click(mapBox.x + station.x, mapBox.y + station.y);
assert.equal(await page.evaluate(() => JSON.stringify(window.__state.point)), pinBefore, "a click on a station must not move the pin");
// flood hazard: the 30 m image, drawn under the stations even when switched on last, with its legend note saying what blank means
await page.click('#layers input[data-layer="flood"]');
await page.waitForFunction(() => window.__map.getLayer("lyr-flood-flood") && window.__map.isSourceLoaded("layer_flood"), { timeout: 30000 });
const order = await page.evaluate(() => window.__map.getStyle().layers.map((l) => l.id));
assert.ok(order.indexOf("lyr-flood-flood") < order.indexOf("lyr-stations-stations"), "the flood image must sit under the station points");
assert.match(await text(page, "#layers .layer-note"), /belum tentu aman/);
await sleep(800);
await shot(page, "3e-flood");
await page.click('#layers input[data-layer="flood"]');
await page.click('#layers input[data-layer="rivers"]');
assert.equal(await page.evaluate(() => window.__map.getLayoutProperty("lyr-rivers-rivers", "visibility")), "none");
await page.click("#layers .title");

// the finer view (back to the whole region first: the search flew to street level)
await page.evaluate(() => window.__map.jumpTo({ center: [106.85, -6.37], zoom: 9.3 }));
await page.click('#views [data-view="h3"]');
await sleep(3000);
const cells = await page.evaluate(() => window.__map.queryRenderedFeatures({ layers: ["h3-fill"] }).length);
assert.ok(cells > 100, `h3 cells rendered: ${cells}`);
await shot(page, "4-h3");
await page.click('#views [data-view="kecamatan"]');
await sleep(2000);

// estimate: place a pin on the map, fill the form, ask the API
await page.click("#open-estimate");
await page.waitForSelector("#estimate:not([hidden])");
await page.evaluate(() => window.__map.jumpTo({ center: [106.8106, -6.2615], zoom: 10.5 }));
await sleep(2500);
const box = await (await page.$("#map")).boundingBox();
const where = await page.evaluate(() => { const p = window.__map.project([106.8106, -6.2615]); return { x: p.x, y: p.y }; });
await page.mouse.click(box.x + where.x, box.y + where.y);
await sleep(600);
assert.ok(Math.abs(Number(await page.$eval("#lat", (i) => i.value)) + 6.2615) < 0.02);
assert.equal(await page.$eval("#next1", (b) => b.disabled), false);
assert.match(await text(page, "#picked"), /Lokasi dipilih: Kebayoran Baru/);
await page.click("#next1");
await page.waitForSelector('.step[data-step="2"]:not([hidden])');
await shot(page, "5a-step2");
// impossible numbers: the minus key is blocked, a pasted -3 is flagged in Indonesian and blocks the form
await page.type("#bedrooms", "-1");
assert.equal(await page.$eval("#bedrooms", (i) => i.value), "1", "the minus must not be typed");
await page.$eval("#bedrooms", (i) => { i.value = "-3"; i.dispatchEvent(new Event("input", { bubbles: true })); });
assert.match(await page.$eval("#bedrooms", (i) => i.closest(".f").querySelector(".err").textContent), /Isi angka 1 sampai 8/);
assert.equal(await page.$eval("#form", (f) => f.checkValidity()), false);
await page.$eval("#bedrooms", (i) => { i.value = ""; i.dispatchEvent(new Event("input", { bubbles: true })); });
await page.type("#land_area", "150"); await page.type("#building_area", "200"); await page.type("#bedrooms", "4"); await page.type("#bathrooms", "3");
await page.type("#notes", "rumah mewah cluster");
await page.click("#submit");
await page.waitForFunction(() => document.querySelector("#result .big"), { timeout: 90000 });
const result = await text(page, "#result");
assert.match(result, /Perkiraan harga/); assert.match(result, /Rp \d+,\d+ – \d+,\d+ miliar/); assert.match(result, /Kebayoran Baru/); assert.match(result, /Biasanya dijual antara/); assert.match(result, /bisa juga sampai di sini/);
const legendRows = await page.$$eval(".legend-line span", (spans) => spans.map((s) => ({ display: getComputedStyle(s).display, drop: s.querySelector("i").getBoundingClientRect().top - s.getBoundingClientRect().top })));
assert.equal(legendRows.length, 2, "the result legend has two keys");
assert.ok(legendRows.every((r) => r.display === "flex" && r.drop < 8), "each result legend swatch stays on the first line of its text, also when the text wraps");
assert.equal(await page.$eval("#form", (f) => f.hidden), true, "the result is its own step");
await sleep(1200);
await shot(page, "5-estimate");

// why this price: the factors from the API, named in Indonesian with a direction and a strength in words, no numbers
await page.click(".why summary");
const factors = await page.$$eval(".why li", (li) => li.map((n) => n.textContent));
assert.ok(factors.length >= 1 && factors.every((f) => /(Menaikkan|Menurunkan) (sedikit|cukup|banyak)$/.test(f)), `factors: ${factors}`);
await shot(page, "5c-why");
// close to the pin: nearest toll gates, stations and bus stops inside their ranges, each with a distance (the layer files load after the result)
await page.waitForFunction(() => document.querySelectorAll(".nearby .near-group").length === 3, { timeout: 30000 });
const nearby = await text(page, ".nearby");
assert.match(nearby, /Terdekat dari lokasi ini/);
assert.match(nearby, /Gerbang tol terdekat/);
assert.match(nearby, /Stasiun terdekat/);
assert.match(nearby, /\d+ m|\d,\d km/, "a distance is shown");
assert.ok((await page.$$(".near-group")).length === 3, "three groups: toll, stations, bus stops");

// check an ad price: a typed price is read and compared; a bare number asks for a unit
// a price is typed with a unit word: the keyboard must be the full one (not decimal) and the unit buttons must work
assert.equal(await page.$eval(".ask input", (i) => i.inputMode), "text", "the ad-price box needs letters on a phone");
await page.type(".ask input", "4,6");
await page.click('.ask .unit-chips button:nth-child(2)');
assert.equal(await page.$eval(".ask input", (i) => i.value), "4,6 miliar");
await page.click('.ask .unit-chips button:nth-child(1)');
assert.equal(await page.$eval(".ask input", (i) => i.value), "4,6 juta", "a unit already there is replaced");
await page.$eval(".ask input", (i) => { i.value = ""; });
await page.type(".ask input", "4500");
await page.click(".ask .ghost");
assert.match(await text(page, "#result .ask-out"), /satuan/);
await page.$eval(".ask input", (i) => { i.value = ""; });
await page.type(".ask input", "4,6 miliar");
await page.click(".ask .ghost");
assert.match(await text(page, "#result .ask-out"), /Harga iklan ini .*perkiraan/);
await shot(page, "5b-ask");

// share: the link carries the form and opens the same estimate on a fresh page
await page.evaluate(() => { Object.defineProperty(navigator, "share", { value: undefined, configurable: true }); navigator.clipboard.writeText = async (t) => { window.__copied = t; }; });
await page.click(".card .share");
await page.waitForFunction(() => window.__copied);
const link = await page.evaluate(() => window.__copied);
assert.match(link, /\?lat=-6\.\d+&lon=106\.\d+&lt=150&lb=200&kt=4&km=3/);
assert.ok(!link.includes("api="), "the link must not carry the test's API override");
const sharedPage = await open({ width: 1400, height: 900 });
await sharedPage.goto(`${link}&api=http://localhost:8080`, { waitUntil: "networkidle2", timeout: 60000 });
await sharedPage.waitForFunction(() => document.querySelector("#result .big"), { timeout: 90000 });
assert.equal(await sharedPage.$eval("#land_area", (i) => i.value), "150");
assert.equal(await sharedPage.$eval("#welcome", (n) => n.hidden), true, "a shared link skips the welcome card");
assert.match(await text(sharedPage, "#result"), /Rp \d+,\d+ – \d+,\d+ miliar/);
await sharedPage.close();

// a new pin drops the estimate of the old one and returns to step 1
assert.ok(await page.$("#result .big"), "an estimate is on screen before the new pin");
await page.evaluate(() => window.__map.jumpTo({ center: [106.8316, -6.1954], zoom: 10.5 }));
await sleep(2500);
const menteng = await page.evaluate(() => { const p = window.__map.project([106.8316, -6.1954]); return { x: p.x, y: p.y }; });
await page.mouse.click(box.x + menteng.x, box.y + menteng.y);
await sleep(600);
assert.ok(Math.abs(Number(await page.$eval("#lat", (i) => i.value)) + 6.1954) < 0.02, "the pin moved to the new place");
assert.equal(await page.$("#result .card"), null, "a new pin removes the old estimate");
assert.equal(await page.evaluate(() => window.__state.step), 1);
assert.equal(await page.$eval("#form", (f) => f.hidden), false);

// a pin dropped while an estimate is still loading: the late answer is for the old pin and must not draw
await page.click("#next1"); // the form still holds the numbers of the first estimate
await page.evaluate(() => { const real = window.__realFetch = window.fetch; window.fetch = (url, init) => String(url).endsWith("/estimate") ? new Promise((r) => setTimeout(r, 6000)).then(() => real(url, init)) : real(url, init); });
const dropPin = async (lon, lat) => {
  await page.evaluate((c) => window.__map.jumpTo({ center: c, zoom: 10.5 }), [lon, lat]);
  await sleep(2500);
  const p = await page.evaluate((c) => { const q = window.__map.project(c); return { x: q.x, y: q.y }; }, [lon, lat]);
  await page.mouse.click(box.x + p.x, box.y + p.y);
  await sleep(300);
  assert.ok(Math.abs(Number(await page.$eval("#lon", (i) => i.value)) - lon) < 0.05, "the pin moved while the request was loading");
};
await page.click("#submit");
await dropPin(106.6, -6.3);
await sleep(5000); // the delayed answer is back by now
assert.equal(await page.$("#result .card"), null, "an answer for the old pin must not draw after a new pin");
assert.notEqual(await page.evaluate(() => window.__state.step), 3);
assert.equal(await page.$eval("#submit", (b) => b.disabled), false, "the submit button is usable again");

await page.evaluate(() => { window.fetch = window.__realFetch; });

// refusals: the form stops coordinates outside the area; a point in the sea is refused by the API in Indonesian
await page.click('#steps [data-step="1"]');
await page.$eval("details.coords", (d) => { d.open = true; });
await page.$eval("#lat", (i) => { i.value = ""; }); await page.type("#lat", "-6.85");
assert.equal(await page.$eval("#lat", (i) => i.validity.valid), false);
await page.$eval("#lat", (i) => { i.value = ""; }); await page.type("#lat", "-5.95");
await page.$eval("#lon", (i) => { i.value = ""; }); await page.type("#lon", "106.5");
await page.evaluate(() => document.getElementById("form").requestSubmit());
await page.waitForFunction(() => /di luar wilayah Jabodetabek/.test(document.querySelector("#result")?.textContent ?? ""), { timeout: 30000 })
  .catch(async () => assert.fail(`no refusal message; result shows: ${await text(page, "#result")}`));

// a phone
const phone = await open({ width: 390, height: 844, deviceScaleFactor: 2, isMobile: true, hasTouch: true });
const layout = await phone.evaluate(() => ({ scroll: document.documentElement.scrollWidth, inner: window.innerWidth, legendCollapsed: document.getElementById("legend").classList.contains("collapsed") }));
assert.equal(layout.scroll, layout.inner, `horizontal overflow: ${JSON.stringify(layout)}`);
assert.equal(layout.legendCollapsed, true);
await shot(phone, "6-phone");
await phone.click("#help");
assert.equal(await phone.$eval("#open-estimate", (b) => getComputedStyle(b).display), "none", "the welcome sheet replaces the bottom button");
await shot(phone, "6-phone-welcome");
await phone.click("#welcome-map");
await phone.click("#open-estimate");
await sleep(500);
assert.equal(await phone.$eval("#open-estimate", (b) => getComputedStyle(b).display), "none", "an open sheet is not covered by the bottom button");
const sheet = await phone.$eval("#estimate", (n) => { const r = n.getBoundingClientRect(); return { top: r.top, bottom: r.bottom, inner: window.innerHeight }; });
assert.ok(sheet.top >= 0 && sheet.bottom <= sheet.inner + 1, `the estimate sheet does not fit: ${JSON.stringify(sheet)}`);
await shot(phone, "7-phone-estimate");

// phone: an estimate, then a tap on another place removes it and returns to step 1
const tapMap = async (lon, lat) => {
  await phone.evaluate((c) => window.__map.jumpTo({ center: c, zoom: 10.5 }), [lon, lat]);
  await sleep(2500);
  const top = await phone.$eval("#estimate", (n) => n.getBoundingClientRect().top);
  const xy = await phone.evaluate((c, y) => { const q = window.__map.getCenter(); const p = window.__map.project([c[0], c[1]]); return { x: p.x, y: Math.max(20, Math.min(p.y, y)), q: q.lat }; }, [lon, lat], top - 20);
  await phone.touchscreen.tap(xy.x, xy.y);
  await sleep(600);
  return top;
};
const sheetTop = await tapMap(106.8106, -6.2615);
assert.ok(sheetTop > 60, `no map visible above the sheet: ${sheetTop}`);
const phonePin = await phone.evaluate(() => JSON.stringify(window.__state.point));
assert.notEqual(phonePin, "null", "a tap above the sheet places the pin");
await phone.click("#next1");
await phone.type("#land_area", "150"); await phone.type("#building_area", "200"); await phone.type("#bedrooms", "4"); await phone.type("#bathrooms", "3");
await phone.click("#submit");
await phone.waitForFunction(() => document.querySelector("#result .big"), { timeout: 90000 });
await tapMap(106.6, -6.3);
assert.notEqual(await phone.evaluate(() => JSON.stringify(window.__state.point)), phonePin, "the second tap moved the pin");
assert.equal(await phone.$("#result .card"), null, "a new pin removes the old estimate on a phone");
assert.equal(await phone.evaluate(() => window.__state.step), 1);
await shot(phone, "7b-phone-new-pin");

await browser.close();
assert.deepEqual(problems, [], problems.join("\n"));
console.log("e2e ok:", { hostScriptsSkipped: hostScripts.length, legend: legend.length, ...layers, cells, geocoderCalls: geocoderCalls.length, result: result.slice(0, 110) });
