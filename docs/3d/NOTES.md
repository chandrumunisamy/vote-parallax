# 100 People Disagree, in 3D

Open `index.html` directly, or serve this directory with any static file server. On GitHub Pages this page is served at the site root (`docs/index.html`, which loads its assets from `docs/3d/`); `docs/3d/index.html` only redirects there. All runtime assets use relative paths. The site works offline and needs no installation, build command or API key.

## How to read the scene

Each of the 1,275 points is one development-pool sentence pair. Its three shares determine its position on a triangular probability simplex. The opening layer uses the actual human votes. The layer buttons move those same items, in UID order, to the predictions from L1, L2, L3 or fine-tuned RoBERTa. Selecting a reading in the experiment chapter also plots it in the scene.

Height represents the local concentration of sentence pairs with similar splits. Compare the height and position of ridges across layers to see which voting patterns a reader tends to predict. The on-screen mean Jensen–Shannon divergence (JSD) measures the prediction error separately. A point keeps its human plurality colour as it moves. Tied pluralities blend their colours. Items with identical splits coincide. The surface colour blends the three corner colours by location.

The display normalizes each E/N/C triplet to unit sum to absorb rounding in the supplied predictions. On a triangle of side length 2, the horizontal world coordinates are `x = C − E` and `z = √3/3 − √3 × N`. For each layer, the page sums Gaussian weights from nearby items on a mesh with 84 subdivisions per edge. The kernel bandwidth is 0.028 in world coordinates, truncated at four bandwidths. Given the resulting weighted count D, the displayed height is `1.32 × (D / (14 + D))^1.6`. This common monotonic scale keeps both broad human ridges and dense clusters of identical predictions visible. Framing is fixed across layer switches. The grid and brass base are visual guides.

Drag the canvas, or focus it with Tab and use the arrow keys to orbit. Home and the reset button restore the opening orientation. A small scroll-driven camera movement follows the explorer as it leaves the viewport. Reduced motion disables that movement, layer interpolation and voter sorting animations. The camera still responds to deliberate input.

## Number and text provenance

`data.js` embeds two supplied JSON objects without modifying their values. It exposes `data/points.json` as `ATLAS_POINTS` and `data/site_data.json` as `ATLAS_SAMPLES`. The static research text remains readable independently of the renderer.

| Display | Source and meaning |
| --- | --- |
| 1,275 items, five scene layers | Length of `points.uids`. The aligned arrays `y`, `L1`, `L2`, `L3` and `RB` contain human and repeat-averaged predicted shares in E/N/C order. |
| 100 votes per pair | ChaosNLI annotation design and `samples[].votes`. Each case’s three counts sum to 100. Each dot in the case study represents one vote. The initial unsorted arrangement is illustrative, with no voter identities encoded. |
| Case picker, text, model answers | The 36 supplied `samples` provide the item UIDs, premises, hypotheses and disagreement terciles. The opening case is UID `55888c`, with 7 entailment, 52 neutral and 41 contradiction votes. Picker numbers show positions in the current filter. The five names come from `models`. Their answers come from `samples[].answers`, using 0 for E, 1 for N and 2 for C. |
| Case predictions and JSD | `samples[].pred[level]` multiplied by 100 and formatted to one decimal place. Rounded percentages can add to 99.9% or 100.1%. The JSD column displays the supplied `samples[].jsd[level]` to four decimals. |
| 0.0560, 0.0460, 0.0402, 0.0477 bits | The four values in `site_data.summary`, for L1, L2, L3 and RB respectively. The results chart uses these rounded values. The live readout formats the corresponding summary to four decimals. Averaging the per-item `jL1`, `jL2`, `jL3` and `jRB` arrays reproduces the figures. JSD is scored for each repeat before averaging. |
| +0.0058 bits, interval [0.0045, 0.0071], 60% | The paired L2 → L3 development result in `BRIEF.md` and section 3 of `results_dev.md`. Gain is mean L2 JSD minus mean L3 JSD. The 95% interval comes from the premise-cluster bootstrap. Counting items for which `jL3 < jL2` gives the stated percentage when rounded. |
| Three depths, five models, 15 or 320 inputs | `BRIEF.md` and the method in `PROJECT_README.md`. L1 contributes three one-hot features per model, L2 three whole-label log-probabilities per model and L3 64 last-layer principal components per model. RoBERTa-large-MNLI is the separately fine-tuned reference. |
| Width and whitening | The X10 experiment in section 10 of `results_dev.md`, rounded as in `BRIEF.md`. The 15-, 80- and 320-input gains over L2 are +0.0015, +0.0051 and +0.0065 bits. The whitened 320-input gain is +0.0014. All table intervals are the reported 95% premise-bootstrap intervals. X10 refits preprocessing within inner splits, which accounts for its distinct 320-input result. |
| Spearman 0.31, 0.39, 0.45 and 0.36 | The top-share correlations supplied in `BRIEF.md`. Pearson correlation of the average-tie ranks of `items.top` and each of `tL1`, `tL2`, `tL3` and `tRB` reproduces these rounded values. |
| Least and most contested thirds | Section 6 of `results_dev.md` groups items by human vote entropy. The qualitative comparison in Findings follows its L2-versus-L3 and RoBERTa-versus-L3 results. |
| Five folds, three repeats, 321 held-out items | The premise-grouped development protocol and test-split status in `BRIEF.md` and `PROJECT_README.md`. All scores on the site are exploratory development results. The held-out test split has not been scored. |
| Names, years and links | The researcher credit, 2026 project year, IIITDM Kurnool affiliation, ChaosNLI attribution and 2020 publication year come from the brief. Code, report and 2D demo links use the supplied URLs. The case sentences are quoted from the supplied records for illustration. |

## Runtime

There are no third-party libraries or CDN dependencies. The scene uses native WebGL 1.0 and GLSL ES 1.00. It uses the standard-derivatives extension when available. The 1,275 items render in one `gl.POINTS` draw call. Geometry and densities are prepared once, device pixel ratio is capped at 2, and rendering is demand-driven. Off-screen scenes do not keep an animation loop running.

When WebGL is unavailable or its context is lost, a Canvas 2D projection shows the same points, surface, colours and controls. A visible message identifies this mode. The voter display uses SVG and its exact counts are also HTML text. The rest of the interface uses HTML, CSS and browser JavaScript. Fonts come from local font stacks. The small grain texture and identity mark are local assets.

## Verification

- Ran Node syntax checks on every shipped JavaScript file. Checked the embedded objects against both original JSON files, every sample against its full-pool row, every source UID for uniqueness, and all local asset references and fragment links.
- Reproduced the four mean JSDs, the paired gain, the item-level win percentage and the four Spearman correlations from the supplied arrays. Verified all 6,375 plotted positions and checked the mesh and camera bounds.
- Exercised the case controls offline across all 36 samples and all disagreement filters, including wraparound. Checked the vote dots, model answers, displayed percentages and JSD values.
- Loaded the site from disk and from a local static server under `/ladder/3d/`. Tested Chrome with software-rendered WebGL and with WebGL disabled. Inspected desktop and mobile renders. Tested layer switching, plot links, camera drag, keyboard orbit and reset, the guide dialog and focus return, case navigation, findings disclosures, mobile navigation, context loss and reduced motion.
- Checked for horizontal overflow at widths of 320, 400, 680, 768, 1024 and 1440 CSS pixels. Tested the pixel-ratio cap with an emulated device ratio of 3. Page diagnostics reported zero uncaught exceptions or console errors in the two rendering modes. Page resource requests stayed within the local site.

The 60 fps target on physical integrated-GPU hardware remains unmeasured. Mobile checks used viewport emulation. Safari, Firefox, physical touch devices, screen-reader output and the public GitHub Pages deployment were not tested. External links were checked against the brief without requesting their destinations.
