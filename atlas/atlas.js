"use strict";
// Data: data/index.json (all scores), data/blocks/<id>.json (one block), data/land.json (land outline).
{
const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>"']/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
const small = () => innerWidth <= 820;
const HOME = () => small() ? 0.9 : Math.min(2.6, Math.log2(Math.min(innerWidth - 372, innerHeight) / 160));
const RULE = {sunny_row: "sunny row", edge_row: "edge row", building_side: "building side", max_canopy: "maximum canopy", even_spread: "even spread", random: "random"};
const D = {
  zone: ["Greedy, aimed beside buildings", "Adds one tree at a time where its shade lowers radiant heat most, counting only ground 2–6 m from walls."],
  greedy: ["Greedy, whole block", "TreePlanter's method: adds one tree at a time where its shade lowers radiant heat most over the whole block."],
  policy: ["Learned policy", "A small neural network trained in 43 cities to cool the whole block. It plants without running the heat model again."],
  best_rule: ["Best simple rule for the block", "The one of six simple planting rules that cools this block's average most."],
  building_side: ["Building-side rule", "Plants 2–6 m from walls, on their west or equator-facing side. Needs no simulation."]};
const KOP = {A: "Tropical", B: "Arid", C: "Temperate", D: "Continental"};
const DOT = [[74, 121, 150], [122, 178, 214], [214, 238, 255]];               // dim to bright on the dark globe
const HEAT = ["#cde2fb", "#6da7ec", "#3987e5", "#1c5cab", "#0d366b"];         // as in atlas_export.py
const VMAX = 12;                                                              // K, end of the shared map scale
const st = {metric: "block", tree: "small", design: "greedy", cmp: "", q: "", city: null, site: null, block: null};
const on = {cool: true, zone: false, canopy: true, streets: true};
let sites = [], cities = [], pins = {}, req = 0, spin = !calm;

const map = new maplibregl.Map({container: "map", center: [60, 18], zoom: HOME(), maxPitch: 72, attributionControl: {compact: true},
  style: {version: 8, projection: {type: "globe"}, sources: {}, layers: [{id: "sea", type: "background", paint: {"background-color": "#17493a"}}],
    sky: {"atmosphere-blend": 0}}});
map.addControl(new maplibregl.NavigationControl({visualizePitch: true}), "top-right");
map.on("error", e => console.warn("map:", e.error && e.error.message));       // tiles may be blocked or offline; the blocks still work

const mean = a => a.reduce((s, x) => s + x, 0) / a.length;
const score = (s, d, m = st.metric, t = st.tree) => s.v[t][d] ? s.v[t][d][m === "zone" ? 1 : 0] : null;
const avg = (list, d, m, t) => { const v = list.map(s => score(s, d, m, t)).filter(x => x != null); return v.length ? mean(v) : null; };
const k = (v, n = 3) => v == null ? "no design" : v.toFixed(n);
const mix = t => { const u = Math.min(.999, Math.max(0, t)) * 2, i = Math.floor(u); return `rgb(${DOT[i].map((a, c) => Math.round(a + (DOT[i + 1][c] - a) * (u - i)))})`; };

function press(id, v) { for (const b of $(id).querySelectorAll("button")) b.setAttribute("aria-pressed", b.dataset.v === v); }
function draw() {
  press("metric", st.metric); press("tree", st.tree);
  const val = d => st.block ? (T().designs[d] || {})[st.metric] ?? null : avg(sites, d);
  const top = Math.max(...Object.keys(D).map(d => val(d) || 0));
  $("bars").innerHTML = Object.keys(D).map(d => ({d, v: val(d)})).sort((a, b) => (b.v ?? -9) - (a.v ?? -9)).map(({d, v}) =>
    `<button type="button" class="bar" data-d="${d}" aria-pressed="${d === st.design}" ${v == null ? "disabled" : ""}><span>${D[d][0]}</span><b>${k(v)}${v == null ? "" : " K"}</b><i><u style="width:${v == null ? 0 : Math.max(0, 100 * v / top)}%"></u></i></button>`).join("");
  const rule = st.block && T().designs[st.design] && T().designs[st.design].rule;
  $("note").textContent = D[st.design][1] + (st.design === "best_rule" && rule ? ` Here: ${RULE[rule]}.` : "") + (st.block ? "" : ` Values are means over ${sites.length} blocks.`);
  st.block ? drawBlock() : drawWorld();
}
function drawWorld() {
  const r = cities.map(c => ({c, v: avg(c.sites, st.design)})).filter(x => x.v != null).sort((a, b) => b.v - a.v), hi = r[0].v, lo = Math.min(0, r.at(-1).v);
  for (const {c, v} of r) { const i = pins[c.id].querySelector("i"), t = (v - lo) / (hi - lo), z = (9 + 13 * Math.sqrt(t)) * (small() ? .65 : 1); i.style.cssText = `width:${z}px;height:${z}px;background:${mix(t)}`; pins[c.id].title = `${c.name}: ${k(v)} K`; }
  const f = r.filter(x => (x.c.name + " " + x.c.country).toLowerCase().includes(st.q));
  $("list").innerHTML = f.map(({c, v}) => `<button type="button" class="row" data-c="${c.id}"><span>${esc(c.name)}${c.unseen ? "<em>unseen</em>" : ""}</span><i style="width:${Math.max(2, 100 * Math.max(0, v) / hi)}%"></i><b>${k(v)}</b></button>`).join("") || '<p class="muted" style="padding:10px">No study city matches that search.</p>';
  $("lt").textContent = "City mean cooling, K"; $("ramp").style.background = `linear-gradient(90deg,${[0, .5, 1].map(mix)})`;
  $("lv").innerHTML = `<span>${k(lo, 2)}</span><span>${k(hi, 2)}</span>`;
}
const T = () => st.block.trees[st.tree];

// ---------- block view ----------
const fc = a => ({type: "FeatureCollection", features: a});
function ring(lon, lat, r, n, seed) { const dx = r / (111320 * Math.cos(lat * Math.PI / 180)), dy = r / 110540, p = [];
  for (let i = 0; i <= n; i++) { const a = 2 * Math.PI * (i % n) / n, w = seed == null ? 1 : .94 + .06 * Math.sin((i % n) * 2.2 + seed); p.push([lon + dx * w * Math.cos(a), lat + dy * w * Math.sin(a)]); } return p; }
function treeFeats(d, kind) {
  const {h, dia} = T(), out = [], add = (part, coords, o) => out.push({type: "Feature", properties: {kind, part, ...o}, geometry: {type: "Polygon", coordinates: coords}});
  d.pos.forEach(([x, y], t) => {
    const ro = Math.max(3.6, dia * .95);
    add("ring", [ring(x, y, ro, 32), ring(x, y, ro * .72, 32).reverse()]);
    if (kind !== "main") return;
    add("solid", [ring(x, y, .35, 8)], {b: 0, t: h * .45, c: "#6b4a33"});
    [[.74, .34, .54, "#2f7d47"], [1, .46, .70, "#3f9a58"], [.84, .62, .87, "#58b26c"], [.52, .8, 1, "#7cc985"]].forEach(([s, b, e, c], i) => add("solid", [ring(x, y, dia / 2 * s, 14, t + i * 7)], {b: h * b, t: h * e, c}));
    add("solid", [ring(x, y, .2, 6)], {b: h, t: h + 7, c: "#d9480f"}); add("solid", [ring(x, y, 1.1, 12)], {b: h + 7, t: h + 9.2, c: "#d9480f"});
  });
  return out;
}
const ready = new Promise(done => map.on("load", () => {
  map.addSource("land", {type: "geojson", data: "data/land.json"});
  map.addLayer({id: "land", type: "fill", source: "land", paint: {"fill-color": "#2f6b55", "fill-antialias": true}});
  map.addLayer({id: "ground", type: "background", layout: {visibility: "none"}, paint: {"background-color": "#ebe9e2"}});
  for (const s of ["frame", "zone", "canopy", "blg", "main", "ghost"]) map.addSource(s, {type: "geojson", data: fc([])});
  map.addLayer({id: "plot", type: "fill", source: "frame", paint: {"fill-color": "#f8f7f3", "fill-opacity": .92}});
  map.addLayer({id: "zone", type: "fill", source: "zone", paint: {"fill-color": "#f2b134", "fill-opacity": .5}});
  map.addLayer({id: "frame", type: "line", source: "frame", paint: {"line-color": "#16211c", "line-width": 1.5}});
  map.addLayer({id: "ghost", type: "fill", source: "ghost", paint: {"fill-color": "#6b2fa0", "fill-opacity": .95}});
  map.addLayer({id: "ring", type: "fill", source: "main", filter: ["==", ["get", "part"], "ring"], paint: {"fill-color": "#d9480f", "fill-opacity": .95}});
  map.addLayer({id: "canopy", type: "fill-extrusion", source: "canopy", paint: {"fill-extrusion-color": "#9dbf9f", "fill-extrusion-base": ["*", .4, ["get", "h"]], "fill-extrusion-height": ["get", "h"], "fill-extrusion-opacity": .75}});
  map.addLayer({id: "blg", type: "fill-extrusion", source: "blg", paint: {"fill-extrusion-color": "#d8d4ca", "fill-extrusion-height": ["get", "h"], "fill-extrusion-opacity": .93}});
  map.addLayer({id: "main", type: "fill-extrusion", source: "main", filter: ["==", ["get", "part"], "solid"], paint: {"fill-extrusion-color": ["get", "c"], "fill-extrusion-base": ["get", "b"], "fill-extrusion-height": ["get", "t"]}});
  done();
}));
function streets() {                                                          // added on the first block, so the globe itself needs no tile server
  if (map.getSource("osm")) return;
  map.addSource("osm", {type: "vector", url: "https://tiles.openfreemap.org/planet"});
  map.addLayer({id: "st-water", type: "fill", source: "osm", "source-layer": "water", minzoom: 11, paint: {"fill-color": "#c3d5dc"}}, "plot");
  map.addLayer({id: "st-road", type: "line", source: "osm", "source-layer": "transportation", minzoom: 11, filter: ["match", ["geometry-type"], ["LineString", "MultiLineString"], true, false], layout: {"line-cap": "round"},
    paint: {"line-color": "#ffffff", "line-width": ["interpolate", ["exponential", 2], ["zoom"], 12, .6, 18, ["match", ["get", "class"], ["motorway", "trunk", "primary"], 34, ["secondary", "tertiary"], 24, ["path", "rail", "transit"], 3, 14]]}}, "plot");
  map.addLayer({id: "st-blg", type: "fill", source: "osm", "source-layer": "building", minzoom: 13, paint: {"fill-color": "#dcd9d0"}}, "plot");
}
const vis = (id, v) => map.getLayer(id) && map.setLayoutProperty(id, "visibility", v ? "visible" : "none");
function drawBlock() {
  const b = st.block, t = T(), d = t.designs[st.design] || t.designs[st.design = "greedy"];
  const [o, e, , s] = b.corners, [W, H] = b.size_m;                            // rings: start point in metres from the top-left corner, then alternating x and y steps
  const ll = ([x, y]) => [o[0] + (e[0] - o[0]) * x / W + (s[0] - o[0]) * y / H, o[1] + (e[1] - o[1]) * x / W + (s[1] - o[1]) * y / H];
  const walk = r => { let [x, y] = r; const p = [ll([x, y])]; for (let i = 2; i < r.length; i++) { i % 2 ? y += r[i] : x += r[i]; p.push(ll([x, y])); } return p; };
  const poly = a => fc(a.map(p => ({type: "Feature", properties: {h: p.h}, geometry: {type: "Polygon", coordinates: p.g.map(walk)}})));
  map.getSource("main").setData(fc(treeFeats(d, "main")));
  const g = st.cmp && st.cmp !== st.design && t.designs[st.cmp];
  map.getSource("ghost").setData(fc(g ? treeFeats(g, "ghost") : []));
  const url = "data:image/png;base64," + d.png;
  if (map.getSource("cool")) map.getSource("cool").updateImage({url, coordinates: b.corners});
  else { map.addSource("cool", {type: "image", url, coordinates: b.corners}); map.addLayer({id: "cool", type: "raster", source: "cool", paint: {"raster-fade-duration": 0, "raster-resampling": "nearest"}}, "frame"); }
  map.getSource("blg").setData(poly(b.buildings)); map.getSource("canopy").setData(poly(b.canopy));
  map.getSource("zone").setData(poly(b.zone.map(g => ({g, h: 0}))));
  map.getSource("frame").setData({type: "Feature", properties: {}, geometry: {type: "Polygon", coordinates: [[...b.corners, b.corners[0]]]}});
  for (const q of ["cool", "zone", "canopy"]) vis(q, on[q]);
  for (const q of ["st-water", "st-road", "st-blg"]) vis(q, on.streets);
  vis("ground", true);
  $("layers").innerHTML = [["cool", "Cooling", "#3987e5"], ["zone", "Ground beside buildings", "#f2b134"], ["canopy", "Existing trees", "#9dbf9f"], ["streets", "Streets", "#b9b5aa"]].map(([q, n, c]) => `<button type="button" data-l="${q}" aria-pressed="${on[q]}"><s style="background:${c}"></s>${n}</button>`).join("");
  $("cmp").innerHTML = `<option value="">nothing</option>` + Object.keys(D).filter(q => q !== st.design && t.designs[q]).map(q => `<option value="${q}" ${q === st.cmp ? "selected" : ""}>${D[q][0]}</option>`).join("");
  $("facts").innerHTML = [[Math.round(t.base_P) + " °C", "T<sub>mrt</sub> beside buildings before planting"], [d.max.toFixed(1) + " K", "largest drop at one spot"], [Math.round(100 * b.built) + "%", "built over"], [Math.round(100 * b.canopy_share) + "%", "under existing trees"]].map(([a, c]) => `<div><b>${a}</b><span class="small muted">${c}</span></div>`).join("");
  $("lt").innerHTML = "Drop in T<sub>mrt</sub>, 09:00–16:00 mean" + (g ? '. <b style="color:#6b2fa0">Purple rings</b>: compared method' : "");
  $("ramp").style.background = `linear-gradient(90deg,${HEAT})`;                 // square-root scale: the middle of the bar is VMAX/4
  $("lv").innerHTML = `<span>0</span><span>${VMAX / 4} K</span><span>${VMAX} K or more</span>`;
}
function say(t) { $("msg").textContent = t || ""; $("msg").hidden = !t; }
async function openSite(id, fly = true) {
  const s = sites.find(x => x.id === id); if (!s) return close();
  const my = ++req; spin = false; say("Loading the block…");
  let b; try { const r = await fetch(`data/blocks/${id}.json`); if (!r.ok) throw r.status; b = await r.json(); } catch (e) { if (my === req) { say("This block did not load. Check the connection and try again."); setTimeout(() => my === req && say(), 3500); } return; }
  await ready;                                                               // the panel fills at once; a block needs the map layers
  if (my !== req) return; say();
  const c = cities.find(x => x.sites.includes(s)), near = st.site && st.city === c; Object.assign(st, {city: c, site: s, block: b});
  $("cname").textContent = c.name; $("cmeta").textContent = `${c.country}. ${KOP[c.koppen[0]]} climate (Köppen ${c.koppen}). ${c.unseen ? "Unseen city: no training block." : "Block held out from training."}`;
  $("pn").textContent = `Block ${c.sites.indexOf(s) + 1} of ${c.sites.length}`; $("pager").hidden = c.sites.length < 2;
  $("world").hidden = $("find").hidden = true; $("block").hidden = $("facts").hidden = $("tools").hidden = false; $("panel").scrollTop = 0;
  document.body.classList.add("inblock"); streets(); vis("land", false); draw();
  if (location.hash !== "#" + id) history.replaceState(null, "", "#" + id);
  const x = b.corners.map(p => p[0]), y = b.corners.map(p => p[1]), view = {bearing: -24, pitch: 52, padding: small() ? 6 : 30, duration: calm || !fly ? 0 : near ? 1400 : 5200, essential: true};
  map.fitBounds([[Math.min(...x), Math.min(...y)], [Math.max(...x), Math.max(...y)]], view);
}
function close() {
  if (!st.block) return; req++; const c = st.city; Object.assign(st, {city: null, site: null, block: null}); say();
  document.body.classList.remove("inblock"); $("world").hidden = $("find").hidden = false; $("block").hidden = $("facts").hidden = $("tools").hidden = true;
  for (const s of ["blg", "canopy", "zone", "frame", "main", "ghost"]) map.getSource(s).setData(fc([]));
  for (const l of ["cool", "ground", "st-water", "st-road", "st-blg"]) vis(l, false); vis("land", true);
  history.replaceState(null, "", location.pathname); draw();
  map.flyTo({center: [c.lon, Math.max(-30, Math.min(40, c.lat))], zoom: HOME(), pitch: 0, bearing: 0, duration: calm ? 0 : 3200, essential: true});
}
async function boot() {
  let j; try { j = await (await fetch("data/index.json")).json(); } catch (e) { return say("The data did not load. Reload the page to try again."); }
  sites = j.sites; cities = j.cities.map(c => ({...c, sites: sites.filter(s => s.city === c.id)}));
  for (const c of cities) { const e = document.createElement("button"); e.type = "button"; const up = c.unseen && cities.some(o => o.unseen && o !== c && Math.abs(o.lon - c.lon) < 9 && c.lat - o.lat > 0 && c.lat - o.lat < 6);   // label above when it would cover a neighbour
    e.className = "pin" + (c.unseen ? " un" : "") + (up ? " up" : ""); e.innerHTML = `<i></i><span>${esc(c.name)}</span>`; e.onclick = () => openSite(c.sites[0].id); pins[c.id] = e; new maplibregl.Marker({element: e, opacityWhenCovered: "0"}).setLngLat([c.lon, c.lat]).addTo(map); e.setAttribute("aria-label", c.name); }
  $("tab").tBodies[0].innerHTML = Object.keys(D).map(d => `<tr><td>${D[d][0]}</td>${["block", "zone"].map(m => `<td>${k(mean(["small", "large"].flatMap(t => sites.map(s => score(s, d, m, t))).filter(x => x != null)))}</td>`).join("")}</tr>`).join("");
  draw(); const h = location.hash.slice(1); if (h) openSite(h, false);
}
const pick = (id, f) => $(id).addEventListener("click", e => { const b = e.target.closest("button"); if (b && !b.disabled) f(b.dataset); });
pick("metric", d => { st.metric = d.v; on.zone = d.v === "zone"; draw(); });
pick("tree", d => { st.tree = d.v; draw(); });
pick("bars", d => { st.design = d.d; if (st.cmp === d.d) st.cmp = ""; draw(); const b = $("bars").querySelector(`[data-d=${d.d}]`); if (b) b.focus({preventScroll: true}); });
pick("list", d => openSite(cities.find(c => c.id === d.c).sites[0].id));
pick("layers", d => { on[d.l] = !on[d.l]; draw(); });
const step = n => { const a = st.city.sites; openSite(a[(a.indexOf(st.site) + n + a.length) % a.length].id); };
$("prev").onclick = () => step(-1); $("next").onclick = () => step(1); $("back").onclick = close;
$("cmp").onchange = e => { st.cmp = e.target.value; draw(); };
$("q").oninput = e => { st.q = e.target.value.trim().toLowerCase(); drawWorld(); };
$("aboutBtn").onclick = () => $("about").showModal();
addEventListener("hashchange", () => location.hash.length > 1 ? openSite(location.hash.slice(1)) : close());
addEventListener("keydown", e => { if (e.key === "Escape" && st.block && !$("about").open) close(); });
for (const ev of ["mousedown", "touchstart", "wheel"]) map.getCanvasContainer().addEventListener(ev, () => { spin = false; }, {passive: true});
map.on("zoom", () => document.body.classList.toggle("names", map.getZoom() > 3));
(function turn() { requestAnimationFrame(turn); if (spin && !st.block && cities.length && !map.isMoving() && !document.hidden) { const c = map.getCenter(); map.jumpTo({center: [c.lng + .04, c.lat]}); } })();
window.atlas = {map, st};
boot();
}
