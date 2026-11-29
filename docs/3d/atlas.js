(() => {
  "use strict";

  const one = selector => document.querySelector(selector);
  const all = selector => Array.from(document.querySelectorAll(selector));
  const guide = one("#guide-dialog");
  const menu = one("#menu-button");
  const nav = one("#main-nav");

  function closeMenu(restoreFocus = false) {
    menu.setAttribute("aria-expanded", "false");
    menu.setAttribute("aria-label", "Open navigation");
    nav.classList.remove("open");
    if (restoreFocus) menu.focus();
  }
  menu.addEventListener("click", () => {
    if (nav.classList.contains("open")) return closeMenu();
    nav.classList.add("open");
    menu.setAttribute("aria-expanded", "true");
    menu.setAttribute("aria-label", "Close navigation");
  });
  document.addEventListener("click", event => {
    if (!event.target.closest(".mast")) closeMenu();
  });
  document.addEventListener("keydown", event => {
    if (event.key === "Escape" && menu.getAttribute("aria-expanded") === "true") closeMenu(true);
  });
  nav.addEventListener("click", event => {
    if (event.target.closest("a")) closeMenu();
  });

  const links = all("#main-nav a");
  const anchors = links.map(link => one(link.hash));
  let navFrame = 0;
  function updateNavigation() {
    navFrame = 0;
    const threshold = innerHeight * .35;
    let index = 0;
    anchors.forEach((section, i) => {
      if (section.getBoundingClientRect().top <= threshold) index = i;
    });
    if (Math.ceil(scrollY + innerHeight) >= document.documentElement.scrollHeight) index = anchors.length - 1;
    links.forEach((link, i) => {
      if (index === i) link.setAttribute("aria-current", "location");
      else link.removeAttribute("aria-current");
    });
  }
  window.addEventListener("scroll", () => {
    if (!navFrame) navFrame = requestAnimationFrame(updateNavigation);
  }, {passive: true});
  updateNavigation();

  one("#open-guide").addEventListener("click", () => guide.showModal());
  one("#close-guide").addEventListener("click", () => guide.close());
  guide.addEventListener("close", () => one("#open-guide").focus({preventScroll: true}));
  guide.addEventListener("click", event => {
    if (event.target !== guide) return;
    const rect = guide.getBoundingClientRect();
    if (event.clientX < rect.left || event.clientX > rect.right || event.clientY < rect.top || event.clientY > rect.bottom) guide.close();
  });

  const descriptions = {
    y: ["Human votes", "Each point is one sentence pair. Peaks mark clusters of similar vote splits."],
    L1: ["L1 · Answers", "Predictions from the five written answers."],
    L2: ["L2 · Confidence", "Predictions from the probabilities of the full label words."],
    L3: ["L3 · Hidden state", "Predictions from the last hidden layer before the label."],
    RB: ["RoBERTa", "Predictions from the fine-tuned reference model."]
  };
  const canvas = one("#terrain");
  const notice = one("#fallback-notice");
  const layerButtons = all("[data-layer]");
  const readingLinks = all("[data-show]");
  const readout = one("#layer-readout");
  let terrain;
  try {
    terrain = window.createTerrain({
      canvas,
      points: window.ATLAS_POINTS,
      labels: all(".terrain-stage .corner"),
      onFallback: () => {
        notice.hidden = false;
        one("#scene-status").lastChild.textContent = " Projected view";
      }
    });
  } catch (error) {
    console.error("The probability landscape could not be drawn.", error);
    notice.textContent = "The landscape could not be drawn. Explore the sentence pairs and results below.";
    notice.hidden = false;
    one("#scene-status").textContent = "View unavailable";
    one("#reset-view").disabled = true;
    [...layerButtons, ...readingLinks].forEach(button => { button.disabled = true; });
    return;
  }
  function selectLayer(key) {
    terrain.setLayer(key);
    layerButtons.forEach(button => button.setAttribute("aria-pressed", String(button.dataset.layer === key)));
    const [name, description] = descriptions[key];
    const score = key === "y" ? "" : " Mean JSD " + window.ATLAS_SAMPLES.summary[key].toFixed(4) + " bits.";
    const heading = document.createElement("strong");
    heading.textContent = name;
    readout.replaceChildren(heading, document.createTextNode(" · " + description + score));
    canvas.setAttribute("aria-label", "Probability landscape of 1,275 sentence pairs. " + name + ". " + description + " Use the arrow keys to orbit.");
  }
  layerButtons.forEach(button => button.addEventListener("click", () => selectLayer(button.dataset.layer)));
  readingLinks.forEach(button => button.addEventListener("click", () => {
    selectLayer(button.dataset.show);
    one("#explorer").scrollIntoView({block: "start"});
    canvas.focus({preventScroll: true});
  }));
  one("#reset-view").addEventListener("click", () => terrain.reset());
})();
