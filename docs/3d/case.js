(() => {
  "use strict";

  function mountCaseExplorer() {
    const root = document.getElementById("case-explorer");
    const data = window.ATLAS_SAMPLES;
    if (!root || !data?.samples?.length) return;

    const labels = ["Entailment", "Neutral", "Contradiction"];
    const kinds = ["Clear-cut", "Mixed", "Contested"];
    const readings = [
      ["L1", "L1 · Answers"],
      ["L2", "L2 · Confidence"],
      ["L3", "L3 · Hidden state"],
      ["RB", "RoBERTa"],
    ];
    const featured = data.samples.find(sample => sample.uid === "55888c");
    const samples = featured
      ? [featured, ...data.samples.filter(sample => sample !== featured)]
      : data.samples;
    let available = samples;
    let position = 0;
    let hasEntered = false;
    let firstFrame = 0;
    let secondFrame = 0;
    const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)");

    root.innerHTML = `
      <div class="case-toolbar">
        <label class="case-filter"><span>Disagreement</span>
          <select id="case-filter">
            <option value="all">All examples</option>
            <option value="0">Clear-cut</option>
            <option value="1">Mixed</option>
            <option value="2">Contested</option>
          </select>
        </label>
        <div class="case-pager">
          <button type="button" id="case-previous" aria-label="Previous example">←</button>
          <select id="case-select" aria-label="Choose a sentence pair"></select>
          <button type="button" id="case-next" aria-label="Next example">→</button>
        </div>
      </div>
      <div class="case-spread">
        <div class="case-pair">
          <div class="case-identity"><span id="case-uid"></span><span id="case-kind"></span></div>
          <dl class="case-sentences">
            <dt>Premise</dt><dd id="case-premise"></dd>
            <dt>Hypothesis</dt><dd id="case-hypothesis"></dd>
          </dl>
        </div>
        <div class="case-voters">
          <div class="case-block-header">
            <h3>Human votes</h3>
            <span class="case-unit">One dot per voter</span>
          </div>
          <svg id="case-swarm" viewBox="0 0 300 102" aria-hidden="true" focusable="false"></svg>
          <ul id="case-tallies" aria-label="Human vote counts"></ul>
        </div>
      </div>
      <div class="case-readouts">
        <div class="case-answers">
          <h3>What the models wrote</h3>
          <dl id="case-models"></dl>
        </div>
        <div class="case-predictions">
          <h3>Predicted vote split</h3>
          <table>
            <caption class="case-sr">Predicted label shares and mean divergence from the human votes for this example</caption>
            <thead><tr>
              <th scope="col">Reading</th>
              <th scope="col"><abbr title="Entailment">E</abbr></th>
              <th scope="col"><abbr title="Neutral">N</abbr></th>
              <th scope="col"><abbr title="Contradiction">C</abbr></th>
              <th scope="col"><abbr title="Jensen–Shannon divergence">JSD</abbr><span> (bits)</span></th>
            </tr></thead>
            <tbody id="case-splits"></tbody>
          </table>
        </div>
      </div>
      <p id="case-announcement" aria-live="polite" aria-atomic="true" class="case-sr"></p>`;

    const get = id => root.querySelector("#" + id);
    const picker = get("case-select");
    const swarm = get("case-swarm");
    const create = (tag, value) => {
      const el = document.createElement(tag);
      el.textContent = value;
      return el;
    };

    // Fill concentric hexagonal shells so every vote has a distinct, stable seat.
    const seats = [];
    for (let row = -9; row <= 9; row++) {
      for (let column = -9; column <= 9; column++) {
        const x = (column + row / 2) * 7.7;
        const y = row * Math.sqrt(3) / 2 * 7.7;
        seats.push({ x, y, distance: x * x + y * y });
      }
    }
    seats.sort((a, b) => a.distance - b.distance || a.y - b.y || a.x - b.x);
    const count = samples[0].votes.reduce((sum, value) => sum + value, 0);
    const dots = Array.from({ length: count }, (_, index) => {
      const dot = document.createElementNS("http://www.w3.org/2000/svg", "circle");
      dot.setAttribute("r", "2.75");
      dot.style.setProperty("--case-delay", ((index * 17) % 107) + "ms");
      swarm.append(dot);
      return dot;
    });
    const tallies = labels.map((label, index) => {
      const item = document.createElement("li");
      item.dataset.label = index;
      const number = document.createElement("strong");
      item.append(number, create("span", label));
      get("case-tallies").append(item);
      return number;
    });
    const answers = data.models.map(model => {
      const answer = document.createElement("dd");
      get("case-models").append(create("dt", model), answer);
      return answer;
    });
    const rows = readings.map(([, name]) => {
      const row = document.createElement("tr");
      const heading = create("th", name);
      heading.scope = "row";
      row.append(heading);
      const cells = Array.from({ length: 4 }, () => {
        const cell = document.createElement("td");
        row.append(cell);
        return cell;
      });
      get("case-splits").append(row);
      return cells;
    });

    function arrange(dottedGrid) {
      let index = 0;
      available[position].votes.forEach((votes, label) => {
        for (let n = 0; n < votes; n++, index++) {
          const dot = dots[index];
          // The unsorted arrangement is illustrative; voter identities are unavailable.
          const slot = (index * 37) % dots.length;
          const x = dottedGrid ? 55 + (slot % 20) * 10 : 50 + label * 100 + seats[n].x;
          const y = dottedGrid ? 31 + Math.floor(slot / 20) * 10 : 51 + seats[n].y;
          dot.dataset.label = dottedGrid ? "unsorted" : label;
          dot.style.transform = `translate(${x}px,${y}px)`;
        }
      });
    }

    function sortOnEntry() {
      if (hasEntered) return;
      hasEntered = true;
      if (reduceMotion.matches) {
        arrange(false);
        return;
      }
      firstFrame = requestAnimationFrame(() => {
        secondFrame = requestAnimationFrame(() => arrange(false));
      });
    }

    function update(announce = true) {
      const sample = available[position];
      picker.value = String(position);
      get("case-uid").textContent = "Item " + sample.uid;
      get("case-kind").textContent = kinds[sample.tercile];
      get("case-premise").textContent = sample.premise;
      get("case-hypothesis").textContent = sample.hypothesis;
      sample.votes.forEach((votes, i) => { tallies[i].textContent = votes; });
      sample.answers.forEach((answer, i) => {
        answers[i].textContent = labels[answer];
        answers[i].dataset.label = answer;
      });
      readings.forEach(([key], i) => {
        sample.pred[key].forEach((share, j) => {
          rows[i][j].textContent = (100 * share).toFixed(1) + "%";
        });
        rows[i][3].textContent = sample.jsd[key].toFixed(4);
      });
      arrange(!hasEntered && !reduceMotion.matches);
      if (announce) {
        get("case-announcement").textContent = `Example ${position + 1} of ${available.length}. ${kinds[sample.tercile]}. ` +
          sample.votes.map((n, i) => n + " " + labels[i].toLowerCase()).join(", ") + ".";
      }
    }

    function fillPicker() {
      picker.replaceChildren(...available.map((sample, i) => {
        const opt = create("option", `Case ${String(i + 1).padStart(2, "0")} / ${available.length}`);
        opt.value = String(i);
        return opt;
      }));
    }

    function step(direction) {
      position = (position + direction + available.length) % available.length;
      update();
    }
    get("case-previous").addEventListener("click", () => step(-1));
    get("case-next").addEventListener("click", () => step(1));
    picker.addEventListener("change", () => {
      position = Number(picker.value);
      update();
    });
    get("case-filter").addEventListener("change", event => {
      const current = available[position];
      const filter = event.target.value;
      available = filter === "all" ? samples : samples.filter(s => s.tercile === Number(filter));
      position = Math.max(0, available.indexOf(current));
      fillPicker();
      update();
    });

    fillPicker();
    update(false);
    if ("IntersectionObserver" in window) {
      const observer = new IntersectionObserver(entries => {
        if (entries.some(entry => entry.isIntersecting)) {
          sortOnEntry();
          observer.disconnect();
        }
      }, { threshold: 0.45 });
      observer.observe(swarm);
    } else {
      sortOnEntry();
    }
    reduceMotion.addEventListener("change", () => {
      if (reduceMotion.matches) {
        cancelAnimationFrame(firstFrame);
        cancelAnimationFrame(secondFrame);
        arrange(false);
      }
    });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", mountCaseExplorer, { once: true });
  } else {
    mountCaseExplorer();
  }
})();
