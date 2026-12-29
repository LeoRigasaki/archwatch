const $ = (id) => document.getElementById(id),
  esc = encodeURIComponent,
  search = new URLSearchParams(location.search);
const publishers = ["", ...Object.keys(icons).sort()],
  img = (p) => '<img alt="" src="' + icons[p] + '">';
let selected = [],
  pub = publishers.find((x) => x === search.get("publisher")) || "",
  mode = "All",
  page = 0;
$("q").value = search.get("q") || "";
const art = (m) => {
  let [t, l, r, d] = m.c,
    out =
      '<svg class="stack" viewBox="0 0 120 120" aria-hidden="true" stroke-linejoin="round" stroke-width="1.1" stroke="' +
      d +
      '">';
  function slab(x, y, w, h, top, left, right) {
    return (
      '<g transform="translate(' +
      x +
      " " +
      y +
      ')"><path fill="' +
      left +
      '" d="M-' +
      w +
      " 0l" +
      w +
      " " +
      w * 0.43 +
      "v" +
      h +
      "l-" +
      w +
      " -" +
      w * 0.43 +
      'Z"/><path fill="' +
      right +
      '" d="M0 ' +
      w * 0.43 +
      "l" +
      w +
      " -" +
      w * 0.43 +
      "v" +
      h +
      "l-" +
      w +
      " " +
      w * 0.43 +
      'Z"/><path fill="' +
      top +
      '" d="M-' +
      w +
      " 0L0 -" +
      w * 0.43 +
      " " +
      w +
      " 0 0 " +
      w * 0.43 +
      'Z"/></g>'
    );
  }
  let n = m.l < 30 ? 2 : m.l < 60 ? 3 : 4;
  for (let i = 0; i < n; i++)
    out += slab(60, 82 - i * 10, 49, 8, i === n - 1 ? t : "#fff", i % 2 ? l : t, i % 2 ? r : l);
  let y = 82 - (n - 1) * 10;
  for (let i = -1; i <= 1; i++)
    for (let j = -1; j <= 1; j++)
      if (m.k === "MoE" || i === 0)
        out += slab(
          60 + (j - i) * 13,
          y - 10 + (i + j) * 5.6,
          11,
          9,
          i === 0 ? r : "#fff",
          i === 0 ? r : t,
          i === 0 ? d : l,
        );
  return out + "</svg>";
};
const front = [
  "DeepSeek-R1",
  "Meta-Llama-3-8B-Instruct",
  "Kimi K3",
  "Qwen3-Next-80B-A3B-Instruct",
  "Gemma 4 12B",
  "gpt-oss-20b",
];
models.sort(
  (a, b) =>
    (front.includes(a.name) ? front.indexOf(a.name) : 50) - (front.includes(b.name) ? front.indexOf(b.name) : 50),
);
for (let p of publishers) $("mobile").add(new Option(p || "Publishers", p));
const clean = (s) => s.toLowerCase().replace(/[^a-z0-9]/g, "");
function draw() {
  $("mobile").value = pub;
  $("publishers").innerHTML = publishers
    .map(
      (p, i) =>
        '<button class="pub" aria-pressed="' +
        (p === pub) +
        '" onclick="choose(' +
        i +
        ')">' +
        (p
          ? img(p)
          : '<svg width="20" height="20" stroke="currentColor" stroke-width="1.5" fill="none"><path d="M3 3h5v5H3zM12 3h5v5h-5zM3 12h5v5H3zM12 12h5v5h-5z"/></svg>') +
        (p || "All publishers") +
        "<span>" +
        models.filter((m) => !p || m.p === p).length +
        "</span></button>",
    )
    .join("");
  $("mode").innerHTML = ["All", "Dense", "MoE", "Hybrid"]
    .map(
      (x) => '<button aria-pressed="' + (x === mode) + '" onclick="filterMode(this.innerText)">' + x + "</button>",
    )
    .join("");
  let words = $("q").value.split(/\s+/).map(clean);
  let hits = models.filter(
    (m) =>
      (!pub || m.p === pub) &&
      (mode === "All" ||
        mode === m.k ||
        (mode === "Hybrid" && m.types.some((t) => /mamba|linear|conv/.test(t)))) &&
      (!$("size").value || Number($("size").value) === (m.b < 1e10 ? 0 : m.b < 1e11 ? 1 : 2)) &&
      words.every((w) => clean([m.id, m.name, m.p, m.a, m.k, ...m.types].join(" ")).includes(w)),
  );
  if ($("sort").value)
    hits.sort((a, b) =>
      $("sort").value === "a" ? a.name.localeCompare(b.name) : ($("sort").value === "s" ? 1 : -1) * (a.b - b.b),
    );
  let start = page * 6;
  $("cards").innerHTML =
    hits
      .slice(start, start + 6)
      .map((m) => {
        let i = models.indexOf(m),
          active = selected.includes(i),
          size =
            m.b >= 1e12
              ? (m.b / 1e12).toFixed(2) + "T"
              : m.b < 1e9
                ? Math.round(m.b / 1e6) + "M"
                : parseFloat((m.b / 1e9).toFixed(1)) + "B";
        return (
          '<article class="model ' +
          (active ? "on" : "") +
          '"><a href="/models/' +
          m.id.toLowerCase() +
          '"><span class="badge">' +
          img(m.p) +
          m.p +
          "</span><strong>" +
          m.name +
          '</strong><span class="metrics"><b>' +
          size +
          "</b> · " +
          m.l +
          " layers · " +
          m.k +
          '<br></span><span class="metrics">' +
          m.a +
          "</span>" +
          art(m) +
          '</a><button class="check" title="Compare ' +
          m.name +
          '" aria-pressed="' +
          active +
          '" onclick="toggle(' +
          i +
          ')">' +
          (active ? "✓" : "+") +
          "</button></article>"
        );
      })
      .join("") ||
    '<div class="empty">No matching models. <button onclick="resetAll()">Clear filters</button></div>';
  $("count").innerText =
    (hits.length ? start + 1 + "–" + Math.min(start + 6, hits.length) + " of " : "") + hits.length + " models";
  $("pages").innerHTML =
    "<button " +
    (page ? "" : "disabled") +
    ' onclick="go(-1)">← Back</button><span class="pageNum"> ' +
    (hits.length ? page + 1 : 0) +
    " / " +
    Math.ceil(hits.length / 6) +
    " </span><button " +
    (start + 6 < hits.length ? "" : "disabled") +
    ' onclick="go(1)">Next →</button>';
  $("tray").hidden = !selected.length;
  $("pair").innerHTML =
    "<b>Compare</b>" +
    selected
      .map(
        (i) =>
          '<button class="selected" title="Remove ' +
          models[i].name +
          '" onclick="toggle(' +
          i +
          ')">' +
          img(models[i].p) +
          "<span>" +
          models[i].name +
          "</span> ×</button>",
      )
      .join("") +
    (selected.length === 1
      ? "<span>Pick one more</span>"
      : '<a class="blue" href="/compare?a=' +
        esc(models[selected[0]]?.id) +
        "&b=" +
        esc(models[selected[1]]?.id) +
        '">Compare →</a>');
  document.querySelectorAll(".check[aria-pressed=false]").forEach((b) => (b.disabled = selected.length >= 2));
}
function toggle(i) {
  selected = selected.includes(i) ? selected.filter((x) => x !== i) : selected.concat(i);
  draw();
}
function go(delta) {
  page += delta;
  draw();
  window.scrollTo(0, 0);
}
function filterMode(x) {
  mode = x;
  page = 0;
  draw();
}
function choose(i) {
  pub = publishers[i];
  page = 0;
  draw();
}
function resetAll() {
  pub = "";
  $("q").value = $("size").value = $("sort").value = "";
  filterMode("All");
}
$("reset").onclick = resetAll;
$("mobile").onchange = (e) => choose(e.target.selectedIndex);
for (let k of ["q", "size", "sort"])
  $(k).oninput = () => {
    page = 0;
    draw();
  };
document.onkeydown = (e) => {
  if ((e.key === "k" && (e.metaKey || e.ctrlKey)) || (e.key === "/" && e.target !== $("q"))) {
    e.preventDefault();
    $("q").focus();
    $("q").select();
  }
  if (e.key === "Enter" && e.target === $("q")) document.querySelector(".model a")?.click();
};
draw();
