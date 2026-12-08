/* Explainer site. Chapters 1-3 are computed live from the market parameters in js/ac.js
   (the same numbers as market.py and the same formulas as ac.py). Chapters 4-7 read
   data/results.json (or data/results.js when opened from disk) and fall back to the
   labelled placeholder in js/placeholder.js. */
(function () {
  "use strict";

  var P = AC.params();
  var css = getComputedStyle(document.documentElement);
  var C = {
    ink: css.getPropertyValue("--ink").trim(),
    ink2: css.getPropertyValue("--ink-2").trim(),
    rule: css.getPropertyValue("--rule").trim(),
    you: css.getPropertyValue("--you").trim(),
    market: css.getPropertyValue("--market").trim(),
    sans: css.getPropertyValue("--sans").trim(),
    panel: css.getPropertyValue("--panel").trim(),
    grey: css.getPropertyValue("--grey").trim(),
    dreamFill: css.getPropertyValue("--dream-fill").trim()
  };
  var reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  function $(id) { return document.getElementById(id); }
  function fmt(n, d) { return n.toLocaleString("en-US", { minimumFractionDigits: d || 0, maximumFractionDigits: d || 0 }); }
  function money(n, d) { return (n < 0 ? "-$" : "$") + fmt(Math.abs(n), d); }
  function pct(f, d) { return fmt(100 * f, d === undefined ? 1 : d) + "%"; }

  /* ---------- tooltips for unavoidable terms ---------- */
  var tip = $("tip"), tipOwner = null;
  function showTip(el) {
    tipOwner = el;
    tip.textContent = el.getAttribute("data-tip");
    tip.hidden = false;
    var r = el.getBoundingClientRect(), w = tip.offsetWidth, h = tip.offsetHeight;
    var left = Math.min(Math.max(8, r.left + r.width / 2 - w / 2), window.innerWidth - w - 8);
    var top = r.top - h - 8;
    if (top < 8) top = r.bottom + 8;
    tip.style.left = left + "px";
    tip.style.top = top + "px";
  }
  function hideTip() { tip.hidden = true; tipOwner = null; }
  document.querySelectorAll(".term").forEach(function (el) {
    el.setAttribute("tabindex", "0");
    el.addEventListener("mouseenter", function () { showTip(el); });
    el.addEventListener("mouseleave", hideTip);
    el.addEventListener("focus", function () { showTip(el); });
    el.addEventListener("blur", hideTip);
    el.addEventListener("click", function (e) { e.stopPropagation(); tipOwner === el ? hideTip() : showTip(el); });
  });
  document.addEventListener("click", hideTip);
  document.addEventListener("keydown", function (e) { if (e.key === "Escape") hideTip(); });
  window.addEventListener("scroll", hideTip, { passive: true });

  /* ---------- Chart.js defaults ---------- */
  Chart.defaults.font.family = C.sans;
  Chart.defaults.font.size = 13;
  Chart.defaults.color = C.ink2;
  Chart.defaults.borderColor = C.rule;
  Chart.defaults.animation = false;
  Chart.defaults.maintainAspectRatio = false;
  Chart.defaults.plugins.legend.display = false;
  Chart.defaults.plugins.tooltip.backgroundColor = C.ink;
  Chart.defaults.plugins.tooltip.titleFont = { weight: "600" };
  Chart.defaults.plugins.tooltip.padding = 8;
  Chart.defaults.plugins.tooltip.cornerRadius = 3;
  Chart.defaults.elements.point.radius = 0;
  Chart.defaults.elements.line.borderWidth = 2.5;

  function axisTitle(text) { return { display: true, text: text, color: C.ink2, font: { size: 13 } }; }

  /* Vertical accent line at a given x value: marks the choice "you" made. */
  var youLine = {
    id: "youLine",
    afterDatasetsDraw: function (chart, args, opts) {
      if (opts.x === undefined || opts.x === null) return;
      var xs = chart.scales.x, area = chart.chartArea, px = xs.getPixelForValue(opts.x);
      var ctx = chart.ctx;
      ctx.save();
      ctx.strokeStyle = C.you;
      ctx.lineWidth = 1.5;
      ctx.setLineDash([3, 3]);
      ctx.beginPath(); ctx.moveTo(px, area.top); ctx.lineTo(px, area.bottom); ctx.stroke();
      ctx.restore();
    }
  };
  Chart.register(youLine);
  // Canvas text is drawn once; redraw when the web font arrives.
  if (document.fonts) document.fonts.ready.then(function () {
    Object.values(Chart.instances).forEach(function (c) { c.update(); });
  });

  /* ---------- Chapter 1: the queue of buyers ---------- */
  (function chapter1() {
    var ROW = 5000, ROWS = 20;
    var rowDrop = 2 * P.eta * ROW / P.tau;      // fill = S - eta*n is the average over a line that is 1/(2 eta) shares deep per $
    var queue = $("queue"), slider = $("sell-size");
    var st, rows = [], anim = null;

    for (var i = 0; i < ROWS; i++) {
      var li = document.createElement("li");
      li.innerHTML = '<span class="price"></span><span class="bar"><span class="left"></span></span>';
      queue.appendChild(li);
      rows.push({ li: li, price: li.firstChild, left: li.querySelector(".left") });
    }

    function reset() {
      if (anim) cancelAnimationFrame(anim);
      anim = null;
      st = { S: P.S0, x: P.X, turn: 1, cost: 0, eaten: 0, sold: false, lastFill: null };
      drawQueue(0);
      update();
      $("ch1-status").textContent = "Pick how many shares to sell this turn, then press Sell.";
    }

    function drawQueue(eaten) {
      for (var i = 0; i < ROWS; i++) {
        var leftFrac = 1 - Math.min(Math.max((eaten - i * ROW) / ROW, 0), 1);
        rows[i].left.style.width = (100 * leftFrac) + "%";
        rows[i].price.textContent = "$" + fmt(st.S - i * rowDrop, 2);
        rows[i].li.classList.toggle("gone", leftFrac === 0);
      }
    }

    function update() {
      var last = st.turn === P.N;
      $("sell-size-out").textContent = fmt(last ? st.x : Math.min(+slider.value, st.x));
      $("turn-out").textContent = st.x === 0 ? "done" : "turn " + st.turn + " of " + P.N;
      $("left-out").textContent = fmt(st.x);
      $("you-fill").style.width = (100 * st.x / P.X) + "%";
      $("avg-out").textContent = st.lastFill === null ? "\u2013" : "$" + fmt(st.lastFill, 2);
      $("cost-out").textContent = money(st.cost);
      $("sell-btn").disabled = st.sold || st.x === 0 || anim !== null;
      $("wait-btn").disabled = !st.sold || st.x === 0 || anim !== null;
      slider.disabled = st.sold || st.x === 0 || last;
    }

    function animate(from, to, ms, done) {
      if (reduceMotion) { drawQueue(to); done(); return; }
      var t0 = performance.now();
      function frame(now) {
        var u = Math.min((now - t0) / ms, 1), e = 1 - Math.pow(1 - u, 2);
        drawQueue(from + (to - from) * e);
        if (u < 1) anim = requestAnimationFrame(frame);
        else { anim = null; done(); }
      }
      anim = requestAnimationFrame(frame);
      update();
    }

    function sell() {
      var n = st.turn === P.N ? st.x : Math.min(+slider.value, st.x);
      var fill = st.S - P.eta * n / P.tau;
      st.cost += n * (P.S0 - fill);
      st.x -= n;
      st.lastFill = fill;
      st.sold = n;
      var lastBuyer = st.S - 2 * P.eta * n / P.tau;
      animate(0, n, 400 + 1400 * n / P.X, function () {
        var msg = "You sold " + fmt(n) + " shares. The first buyer paid $" + fmt(st.S, 2) +
          ", the last only $" + fmt(lastBuyer, 2) + ", so on average you got $" + fmt(fill, 2) + ".";
        if (st.x === 0) {
          var even = AC.expectedCost(P, AC.twapHoldings(P));
          msg += " All sold in " + st.turn + (st.turn === 1 ? " turn" : " turns") + " for a cost of " + money(st.cost) +
            ". Selling the same amount every turn for all " + P.N + " turns would cost about " + money(even) + ".";
        }
        $("ch1-status").textContent = msg;
        update();
      });
    }

    function nextTurn() {
      var n = st.sold;
      st.S -= P.gamma * n;                       // permanent impact stays; the line itself refills
      st.turn += 1;
      st.sold = false;
      animate(n, 0, 700, function () {
        $("ch1-status").textContent = "New buyers have joined the line, but the best price is now $" + fmt(st.S, 2) +
          ", not $" + fmt(P.S0, 2) + (st.turn === P.N ? ". Last turn: everything left must be sold now." : ".");
        update();
      });
    }

    slider.addEventListener("input", update);
    $("sell-btn").addEventListener("click", sell);
    $("wait-btn").addEventListener("click", nextTurn);
    $("reset-btn").addEventListener("click", reset);
    reset();
  })();

  /* ---------- Chapter 2: tug of war ---------- */
  (function chapter2() {
    var ms = [], impact = [], risk = [], total = [];
    for (var m = 1; m <= P.N; m++) {
      var x = AC.evenHoldings(P, m);
      ms.push(m);
      impact.push(AC.expectedCost(P, x));
      risk.push(P.lam * AC.costVariance(P, x));
      total.push(impact[m - 1] + risk[m - 1]);
    }
    var best = ms[total.indexOf(Math.min.apply(null, total))];
    var YMAX = 125000;   // selling everything in 1 turn costs ~$200k; past this the marker sits on the top edge

    var chart = new Chart($("chart2"), {
      type: "line",
      data: {
        labels: ms,
        datasets: [
          { label: "impact cost", data: impact, borderColor: C.market },
          { label: "wobble risk", data: risk, borderColor: C.market, borderDash: [6, 4] },
          { label: "total", data: total, borderColor: C.ink, borderWidth: 3.5 },
          { label: "your choice", data: [], borderColor: C.you, backgroundColor: C.you, pointRadius: 6, showLine: false }
        ]
      },
      options: {
        interaction: { mode: "index", intersect: false },
        scales: {
          x: { type: "linear", reverse: true, min: 1, max: P.N,
               afterBuildTicks: function (ax) { ax.ticks = [20, 15, 10, 5, 1].map(function (v) { return { value: v }; }); },
               title: axisTitle("turns used to sell everything (fewer = faster)"), grid: { display: false } },
          y: { min: 0, max: YMAX, ticks: { stepSize: 25000, callback: function (v) { return v ? "$" + fmt(v / 1000) + "k" : "$0"; } },
               title: axisTitle("cost") }
        },
        plugins: {
          tooltip: {
            filter: function (it) { return it.datasetIndex < 3; },
            callbacks: {
              title: function (items) { return "finish in " + items[0].parsed.x + " turns"; },
              label: function (it) { return " " + it.dataset.label + ": " + money(it.dataset.data[it.dataIndex]); }
            }
          }
        }
      }
    });

    function update() {
      var m = +$("speed").value;
      // The slider says "how fast": right = faster = fewer turns.
      var turns = P.N + 1 - m;
      var i = turns - 1;
      $("speed-out").textContent = turns + (turns === 1 ? " turn" : " turns");
      $("impact-out").textContent = money(impact[i]);
      $("risk-out").textContent = money(risk[i]);
      $("total-out").textContent = money(total[i]);
      var off = total[i] > YMAX;
      chart.data.datasets[3].data = [{ x: turns, y: Math.min(total[i], YMAX) }];
      chart.data.datasets[3].pointStyle = off ? "triangle" : "circle";
      chart.options.plugins.youLine = { x: turns };
      chart.update();
    }
    $("speed").value = 1;
    $("speed").addEventListener("input", update);
    update();

    $("ch2-notice").innerHTML = "<strong>Notice:</strong> the total is lowest when you finish in " + best +
      " turns, at " + money(total[best - 1]) + "; going all-out fast or all-day slow both cost more.";
  })();

  /* ---------- Chapter 3: the perfect plan (Almgren-Chriss) ---------- */
  (function chapter3() {
    var slider = $("lam");
    // Slider is log10(lambda) * 100, from 1e-9 to 10^-4.5, starting at market.py's 1e-6.
    slider.min = -900; slider.max = -450; slider.step = 5; slider.value = Math.round(100 * Math.log10(P.lam));
    var turns = [];
    for (var j = 0; j <= P.N; j++) turns.push(j);
    var twap = AC.twapHoldings(P);

    var chart = new Chart($("chart3"), {
      type: "line",
      data: {
        labels: turns,
        datasets: [
          { label: "perfect plan", data: [], borderColor: C.you, pointRadius: 2.5, pointBackgroundColor: C.you },
          { label: "even selling", data: twap, borderColor: C.ink, borderDash: [6, 4], borderWidth: 2 }
        ]
      },
      options: {
        interaction: { mode: "index", intersect: false },
        scales: {
          x: { type: "linear", min: 0, max: P.N, ticks: { stepSize: 2 }, title: axisTitle("turn"), grid: { display: false } },
          y: { min: 0, max: P.X, ticks: { stepSize: 25000, callback: function (v) { return v ? fmt(v / 1000) + "k" : "0"; } },
               title: axisTitle("shares you still hold") }
        },
        plugins: {
          tooltip: {
            callbacks: {
              title: function (items) { return "after turn " + items[0].parsed.x; },
              label: function (it) { return " " + it.dataset.label + ": " + fmt(it.parsed.y) + " shares left"; }
            }
          }
        }
      }
    });

    function update() {
      var lam = Math.pow(10, +slider.value / 100);
      var p = AC.params({ lam: lam });
      var opt = AC.optimalHoldings(p);
      var perMillion = lam * 1e6;
      $("lam-out").textContent = "\u03bb = " + (perMillion >= 10 ? fmt(perMillion) : perMillion.toPrecision(2)) + " in a million";
      $("first-out").textContent = pct((opt[0] - opt[1]) / P.X);
      $("first-even-out").textContent = pct((twap[0] - twap[1]) / P.X);
      $("saving-out").textContent = money(AC.objective(p, twap) - AC.objective(p, opt));
      chart.data.datasets[0].data = opt;
      chart.update();
    }
    slider.addEventListener("input", update);
    update();
  })();

  /* ---------- Chapters 4-7: results of the learning experiment ---------- */

  /* Shade x >= from as the "never tried" zone. */
  Chart.register({
    id: "zone",
    beforeDatasetsDraw: function (chart, args, opts) {
      if (opts.from === undefined || opts.from === null) return;
      var area = chart.chartArea, x0 = chart.scales.x.getPixelForValue(opts.from), ctx = chart.ctx;
      ctx.save();
      ctx.fillStyle = C.panel;
      ctx.fillRect(x0, area.top, area.right - x0, area.bottom - area.top);
      ctx.fillStyle = C.ink2;
      ctx.font = "600 13px " + C.sans;
      ctx.textAlign = "left";
      ctx.fillText("never tried", x0 + 8, area.top + 18);
      ctx.restore();
    }
  });

  /* Big "PLACEHOLDER" behind the data when the numbers are invented. */
  Chart.register({
    id: "watermark",
    beforeDatasetsDraw: function (chart, args, opts) {
      if (!opts.text) return;
      var a = chart.chartArea, ctx = chart.ctx, size = Math.max(18, Math.min(56, (a.right - a.left) / 9));
      ctx.save();
      ctx.fillStyle = "rgba(27, 27, 26, 0.07)";
      ctx.font = "600 " + size + "px " + C.sans;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(opts.text, (a.left + a.right) / 2, (a.top + a.bottom) / 2);
      ctx.restore();
    }
  });

  /* Faint low-to-high range drawn over each bar of one dataset (dataset.ranges[i] = [lo, hi]). */
  Chart.register({
    id: "rangeBars",
    afterDatasetsDraw: function (chart, args, opts) {
      if (opts.datasetIndex === undefined) return;
      var ds = chart.data.datasets[opts.datasetIndex], meta = chart.getDatasetMeta(opts.datasetIndex), y = chart.scales.y, ctx = chart.ctx;
      if (!ds.ranges) return;
      ctx.save();
      meta.data.forEach(function (bar, i) {
        var r = ds.ranges[i];
        if (!r) return;
        var top = y.getPixelForValue(r[1]), bot = y.getPixelForValue(r[0]), w = Math.max(6, bar.width * 0.3), x0 = bar.x - w / 2;
        ctx.fillStyle = alpha(C.ink, 0.16);
        ctx.fillRect(x0, top, w, bot - top);
        ctx.strokeStyle = alpha(C.ink, 0.55);
        ctx.lineWidth = 1.5;
        ctx.beginPath(); ctx.moveTo(x0, top); ctx.lineTo(x0 + w, top); ctx.moveTo(x0, bot); ctx.lineTo(x0 + w, bot); ctx.stroke();
      });
      ctx.restore();
    }
  });

  /* Horizontal dashed line, e.g. the perfect plan's score. */
  Chart.register({
    id: "hline",
    afterDatasetsDraw: function (chart, args, opts) {
      if (opts.y === undefined || opts.y === null) return;
      var a = chart.chartArea, py = chart.scales.y.getPixelForValue(opts.y), ctx = chart.ctx;
      ctx.save();
      ctx.strokeStyle = C.ink;
      ctx.lineWidth = 1.5;
      ctx.setLineDash([6, 4]);
      ctx.beginPath(); ctx.moveTo(a.left, py); ctx.lineTo(a.right, py); ctx.stroke();
      ctx.restore();
    }
  });

  function interp(xs, ys, x) {
    if (x <= xs[0]) return ys[0];
    for (var i = 1; i < xs.length; i++) {
      if (x <= xs[i]) return ys[i - 1] + (ys[i] - ys[i - 1]) * (x - xs[i - 1]) / (xs[i] - xs[i - 1]);
    }
    return ys[ys.length - 1];
  }

  function loadResults() {
    var fromDisk = location.protocol === "file:";
    return (fromDisk ? Promise.reject() : fetch("data/results.json"))
      .then(function (r) { if (!r.ok) throw new Error(r.status); return r.json(); })
      .catch(function () {
        // Browsers block fetch() for pages opened from disk; a data/results.js file setting
        // window.LWM_RESULTS works there.
        return new Promise(function (resolve, reject) {
          var sc = document.createElement("script");
          sc.src = "data/results.js";
          sc.onload = function () { window.LWM_RESULTS ? resolve(window.LWM_RESULTS) : reject(); };
          sc.onerror = reject;
          document.head.appendChild(sc);
        });
      })
      .catch(function () { return window.LWM_PLACEHOLDER; });
  }

  function segButtons(group, labels, initial, onSelect) {
    group.innerHTML = "";
    var btns = labels.map(function (lbl, i) {
      var b = document.createElement("button");
      b.type = "button";
      b.textContent = lbl;
      b.setAttribute("aria-pressed", i === initial);
      if (i === initial) b.classList.add("on");
      b.addEventListener("click", function () {
        btns.forEach(function (o, j) { o.classList.toggle("on", j === i); o.setAttribute("aria-pressed", j === i); });
        onSelect(i);
      });
      group.appendChild(b);
      return b;
    });
  }

  function viewToggle(fig, onSelect) {
    var btns = fig.querySelectorAll(".seg button");
    btns.forEach(function (b) {
      b.setAttribute("aria-pressed", b.classList.contains("on"));
      b.addEventListener("click", function () {
        btns.forEach(function (o) { o.classList.toggle("on", o === b); o.setAttribute("aria-pressed", o === b); });
        onSelect(b.getAttribute("data-view"));
      });
    });
  }

  function alpha(hex, a) {
    var n = parseInt(hex.slice(1), 16);
    return "rgba(" + (n >> 16) + ", " + ((n >> 8) & 255) + ", " + (n & 255) + ", " + a + ")";
  }

  // Robots trained in the dream, in three groups: wobble dial and doubt dial dreams (one per dial setting)
  // and the disagreement penalty (one per beta, at wobble dial 1).
  function robotGroups(R) {
    return [
      { name: "wobble dial dream", btn: "wobble dial", rows: R.wobble_dial, key: "dial", item: "Wobble dial", axis: "wobble dial", short: "wobble " },
      { name: "doubt dial dream", btn: "doubt dial", rows: R.doubt_dial, key: "dial", item: "Doubt dial", axis: "doubt dial", short: "doubt " },
      { name: "penalty", btn: "penalty", rows: R.penalty, key: "beta", item: "Penalty strength", axis: "penalty strength (beta)", short: "beta " }
    ].filter(function (g) { return g.rows && g.rows.length; });
  }

  function renderResults(R) {
    var ph = !!R.placeholder, mark = ph ? "PLACEHOLDER" : null, tail = ph ? " (placeholder numbers)" : "";
    var groups = robotGroups(R), RR = R;
    if (!groups.length) { RR = window.LWM_PLACEHOLDER; groups = robotGroups(RR); }
    var ph67 = !!RR.placeholder, mark67 = ph67 ? "PLACEHOLDER" : null, tail67 = ph67 ? " (placeholder numbers)" : "";
    ["fig4", "fig5", "fig6", "fig7"].forEach(function (id) {
      var fig = $(id), tag = fig.querySelector(".placeholder-tag"), p = id === "fig6" || id === "fig7" ? ph67 : ph;
      fig.classList.toggle("is-placeholder", p);
      tag.hidden = !p;
      tag.textContent = ph ? "Placeholder data: site/data/results.json does not exist yet, so the numbers in this picture are invented."
        : "Placeholder data: site/data/results.json has no dream results yet, so the numbers in this picture are invented.";
    });
    var maxTried = R.max_tried_pct || 10, triedTxt = String(+maxTried.toFixed(1));
    var imp = R.impact, xs = imp.trade_pct;
    var learned = { fill: imp.temporary_learned, next: imp.permanent_learned };
    // True impact from market.py: temporary eta * n / tau on the fill, permanent gamma * n on the next price.
    function truth(view, pctX) { var n = pctX / 100 * P.X; return view === "fill" ? P.eta * n / P.tau : P.gamma * n; }
    var yTitle = { fill: "price you got: drop per share", next: "next price: drop per share" };

    /* Chapter 4: the apprentice's data and line */
    (function chapter4() {
      var T = R.buffer_trades, X4 = Math.max(20, Math.ceil(2 * maxTried / 10) * 10);
      function dots(view) {
        var ys = view === "fill" ? T.fill_drop : T.price_drop;
        return T.trade_pct.map(function (x, i) { return { x: x, y: ys[i] }; });
      }
      function line(view) {
        var out = [];
        xs.forEach(function (x, i) { if (x <= X4 + 1e-9) out.push({ x: x, y: learned[view][i] }); });
        return out;
      }
      var chart = new Chart($("chart4"), {
        type: "scatter",
        data: {
          datasets: [
            { label: "past trade", data: dots("fill"), pointRadius: 3.5, pointHoverRadius: 5,
              backgroundColor: alpha(C.market, 0.3), borderWidth: 0, order: 1 },
            { label: "apprentice's line", data: line("fill"), showLine: true, borderColor: C.ink, borderWidth: 2, pointRadius: 0, order: 0 }
          ]
        },
        options: {
          scales: {
            x: { min: 0, max: X4, ticks: { callback: function (v) { return v + "%"; } },
                 title: axisTitle("size of one sale (% of your 100,000 shares)"), grid: { display: false } },
            y: { title: axisTitle(yTitle.fill), ticks: { callback: function (v) { return "$" + fmt(v, 2); } } }
          },
          plugins: {
            zone: { from: maxTried }, watermark: { text: mark },
            tooltip: { callbacks: { label: function (it) {
              return " " + it.dataset.label + ": " + fmt(it.parsed.x, 1) + "% sale, $" + fmt(it.parsed.y, 3) + " per share"; } } }
          }
        }
      });
      viewToggle($("fig4"), function (view) {
        chart.data.datasets[0].data = dots(view);
        chart.data.datasets[1].data = line(view);
        chart.options.scales.y.title.text = yTitle[view];
        chart.update();
      });
      $("ch4-notice").innerHTML = "<strong>Notice:</strong> where there are dots the line follows them, but no practice sale was bigger than " +
        triedTxt + "% of the shares, so past that point the line is just the apprentice's guess.";
    })();

    /* Chapter 5: learned vs true impact out to 50% */
    (function chapter5() {
      var view = "fill", slider = $("size5"), xmax = xs[xs.length - 1];
      slider.max = xmax;
      function trueData() { return xs.map(function (x) { return { x: x, y: truth(view, x) }; }); }
      function learnedData() { return xs.map(function (x, i) { return { x: x, y: learned[view][i] }; }); }
      var chart = new Chart($("chart5"), {
        type: "line",
        data: {
          datasets: [
            { label: "real market", data: trueData(), borderColor: C.market, borderDash: [6, 4] },
            { label: "dream", data: learnedData(), borderColor: C.ink, borderWidth: 3 },
            { label: "your sale", data: [], borderColor: C.you, backgroundColor: C.you, pointRadius: 5, showLine: false }
          ]
        },
        options: {
          interaction: { mode: "nearest", axis: "x", intersect: false },
          scales: {
            x: { type: "linear", min: 0, max: xmax, ticks: { stepSize: 10, callback: function (v) { return v + "%"; } },
                 title: axisTitle("size of one sale (% of your 100,000 shares)"), grid: { display: false } },
            y: { min: 0, title: axisTitle(yTitle.fill), ticks: { callback: function (v) { return "$" + fmt(v, 2); } } }
          },
          plugins: {
            zone: { from: maxTried }, watermark: { text: mark },
            tooltip: { filter: function (it) { return it.datasetIndex < 2; }, callbacks: {
              title: function (items) { return fmt(items[0].parsed.x) + "% sale"; },
              label: function (it) { return " " + it.dataset.label + ": $" + fmt(it.parsed.y, 3) + " per share"; } } }
          }
        }
      });
      function update() {
        var x = +slider.value, t = truth(view, x), l = interp(xs, learned[view], x);
        $("size5-out").textContent = x + "%";
        $("true5-out").textContent = "$" + fmt(t, 3);
        $("dream5-out").textContent = "$" + fmt(l, 3);
        $("off5-out").textContent = x === 0 ? "\u2013" : (l >= t ? "+" : "\u2212") + pct(Math.abs(l - t) / t, 0);
        chart.data.datasets[0].data = trueData();
        chart.data.datasets[1].data = learnedData();
        chart.data.datasets[2].data = [{ x: x, y: l }];
        chart.options.plugins.youLine = { x: x };
        chart.options.scales.y.title.text = yTitle[view];
        chart.update();
      }
      viewToggle($("fig5"), function (v) { view = v; update(); });
      slider.addEventListener("input", update);
      update();
      function off(v, x) { var t = truth(v, x); return pct(Math.abs(interp(xs, learned[v], x) - t) / t, 0); }
      $("ch5-notice").innerHTML = "<strong>Notice:</strong> for the price you got, the dream is off by " + off("fill", maxTried) +
        " at a " + triedTxt + "% sale, which it has seen, but by " + off("fill", xmax) + " at " + xmax + "%, which it never has" + tail + ".";
    })();

    function itemLabels(g) { return g.rows.map(function (r) { return String(r[g.key]); }); }
    function startItem(g) { return Math.max(0, g.rows.findIndex(function (r) { return g.key === "beta" ? r.beta === 0.5 : r.dial === 1; })); }
    function setPressed(sel, i) {
      document.querySelectorAll(sel + " button").forEach(function (b, j) { b.classList.toggle("on", j === i); b.setAttribute("aria-pressed", j === i); });
    }
    // Two rows of buttons per figure: which group, then which robot in that group.
    function robotPicker(fig, onChange) {
      var gi = 0, ii = startItem(groups[0]);
      function items() {
        var g = groups[gi];
        fig.querySelector(".item-label").textContent = g.item;
        segButtons(fig.querySelector(".items"), itemLabels(g), ii, function (i) { ii = i; onChange(gi, ii, false); });
      }
      segButtons(fig.querySelector(".modes"), groups.map(function (g) { return g.btn; }), gi, function (i) {
        gi = i; ii = startItem(groups[gi]); items(); onChange(gi, ii, true);
      });
      items();
      return { get: function () { return [gi, ii]; }, setItem: function (i) { ii = i; setPressed("#" + fig.id + " .items", i); onChange(gi, ii, false); } };
    }
    function kToDollars(v) { return v ? "$" + fmt(v / 1000, Math.abs(v) < 1000 ? 1 : 0) + "k" : "$0"; }

    /* Chapter 6: dream score vs real score for each robot */
    (function chapter6() {
      var chart = new Chart($("chart6"), {
        type: "bar",
        data: { labels: [], datasets: [
          { label: "in the dream", data: [], borderWidth: 1.5 },
          { label: "in the real market", data: [], borderWidth: 0 }
        ] },
        options: {
          scales: {
            x: { title: axisTitle(""), grid: { display: false } },
            y: { min: 0, title: axisTitle("total cost, lower is better"), ticks: { callback: kToDollars } }
          },
          interaction: { mode: "index", intersect: false },
          plugins: {
            hline: { y: RR.optimum }, watermark: { text: mark67 }, rangeBars: { datasetIndex: 1 },
            tooltip: { callbacks: { title: function (items) { var g = groups[picker.get()[0]]; return g.name + ", " + g.axis + " " + items[0].label; },
                                    label: function (it) { return " " + it.dataset.label + ": " + money(it.parsed.y); },
                                    afterLabel: function (it) {
                                      var r = it.datasetIndex === 1 && groups[picker.get()[0]].rows[it.dataIndex].real_range;
                                      return r ? " range across 5 practice runs: " + money(r[0]) + " to " + money(r[1]) : "";
                                    } } }
          },
          onClick: function (e, els) { if (els.length) picker.setItem(els[0].index); }
        }
      });
      var picker = robotPicker($("fig6"), draw);
      function draw(gi, i) {
        var g = groups[gi], rows = g.rows;
        chart.data.labels = itemLabels(g);
        chart.options.scales.x.title.text = g.axis;
        chart.data.datasets[0].data = rows.map(function (r) { return r.dream; });
        chart.data.datasets[1].data = rows.map(function (r) { return r.real; });
        chart.data.datasets[1].ranges = rows.map(function (r) { return r.real_range || null; });
        chart.options.scales.y.suggestedMax = Math.max.apply(null, rows.map(function (r) { return r.real_range ? r.real_range[1] : r.real; }));
        chart.data.datasets[0].backgroundColor = rows.map(function (r, j) { return j === i ? C.dreamFill : alpha(C.ink, 0.06); });
        chart.data.datasets[0].borderColor = rows.map(function (r, j) { return j === i ? C.ink : alpha(C.ink, 0.45); });
        chart.data.datasets[1].backgroundColor = rows.map(function (r, j) { return j === i ? C.market : alpha(C.market, 0.4); });
        $("dream6-out").textContent = money(rows[i].dream);
        $("real6-out").textContent = money(rows[i].real);
        var rr = rows[i].real_range;
        $("range6-out").textContent = rr ? "$" + (rr[0] / 1000).toFixed(1) + "k–" + (rr[1] / 1000).toFixed(1) + "k" : "not given";
        $("opt6-out").textContent = money(RR.optimum);
        chart.update();
        notice(g);
      }
      function notice(g) {
        if (g.key === "beta") {
          var b = g.rows.reduce(function (a, r) { return r.real < a.real ? r : a; });
          $("ch6-notice").innerHTML = "<strong>Notice:</strong> with penalty strength " + b.beta + " the robot paid the least in the real market (" + money(b.real) +
            "), because the penalty kept it away from sales the apprentices were unsure about" + tail67 + ".";
          return;
        }
        var w = g.rows.reduce(function (a, r) { return r.real - r.dream > a.real - a.dream ? r : a; });
        var what = "in the " + g.name + " with the dial at " + w.dial;
        var why = g.name !== "wobble dial dream" ? "" : w.dial < 1 ? "; with the dial turned down, holding shares looked safe, so the robot sold too late"
          : w.dial > 1 ? "; with the dial turned up, the robot sold too early" : "";
        $("ch6-notice").innerHTML = "<strong>Notice:</strong> " + (w.real > w.dream
          ? what + " the dream promised " + money(w.dream) + " but the real market charged " + money(w.real) + why
          : "every " + g.name + " robot paid the real market no more than its dream promised, so this dream was never too kind") + tail67 + ".";
      }
      draw.apply(null, picker.get());
    })();

    /* Chapter 7: gap split into the dream's fault and the practice's fault */
    (function chapter7() {
      var chart = new Chart($("chart7"), {
        type: "bar",
        data: { labels: [], datasets: [
          { label: "the dream's fault", data: [] },
          { label: "the practice's fault", data: [] }
        ] },
        options: {
          indexAxis: "y",
          scales: {
            x: { stacked: true, title: axisTitle("extra cost compared with the perfect plan"), ticks: { maxTicksLimit: 7, callback: kToDollars } },
            y: { stacked: true, grid: { display: false } }
          },
          plugins: {
            watermark: { text: mark67 },
            tooltip: { callbacks: { label: function (it) { return " " + it.dataset.label + ": " + money(it.parsed.x); } } }
          },
          onClick: function (e, els) { if (els.length) picker.setItem(els[0].index); }
        }
      });
      var picker = robotPicker($("fig7"), draw);
      function draw(gi, i) {
        var g = groups[gi], rows = g.rows;
        chart.data.labels = itemLabels(g).map(function (l) { return g.short + l; });
        chart.data.datasets[0].data = rows.map(function (r) { return r.world_model; });
        chart.data.datasets[1].data = rows.map(function (r) { return r.optimiser; });
        chart.data.datasets[0].backgroundColor = rows.map(function (r, j) { return j === i ? C.ink : alpha(C.ink, 0.55); });
        chart.data.datasets[1].backgroundColor = rows.map(function (r, j) { return j === i ? C.grey : alpha(C.grey, 0.45); });
        chart.options.scales.y.ticks.color = function (c) { return c.index === i ? C.ink : C.ink2; };
        chart.options.scales.y.ticks.font = function (c) { return { weight: c.index === i ? "600" : "400" }; };
        var t = rows[i];
        $("wm7-out").textContent = money(t.world_model);
        $("opt7-out").textContent = money(t.optimiser);
        $("tot7-out").textContent = money(t.world_model + t.optimiser);
        chart.update();
      }
      draw.apply(null, picker.get());
      var all = [].concat.apply([], groups.map(function (g) { return g.rows; }));
      var o = all.map(function (t) { return t.optimiser; });
      var best = all.reduce(function (a, r) { return r.world_model < a.world_model ? r : a; });
      var bestName = groups.filter(function (g) { return g.rows.indexOf(best) >= 0; })[0];
      var same = Math.max.apply(null, o) - Math.min.apply(null, o) < 1;
      $("ch7-notice").innerHTML = "<strong>Notice:</strong> " + (same
        ? "the practice's fault is the same " + money(o[0]) + " for every robot because it only depends on the real-market robot, so the robots differ only in the dream's fault, which is smallest for the " +
          bestName.name + (bestName.key === "beta" ? " at penalty strength " + best.beta : " with the dial at " + best.dial)
        : "the dream's fault changes from robot to robot far more than the practice's fault") + tail67 + ".";
    })();
  }

  loadResults().then(renderResults);
})();
