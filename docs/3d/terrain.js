/* A probability simplex with one common, data-derived relief scale for every reading. */
(() => {
  "use strict";

  const DIVISIONS = 84;
  const ROOT3 = Math.sqrt(3);
  const FRONT = ROOT3 / 3;
  const BANDWIDTH = 0.028;
  const LAYERS = ["y", "L1", "L2", "L3", "RB"];
  const CORNERS = [[-1, 0, FRONT], [0, 0, -2 * FRONT], [1, 0, FRONT]];
  const PALETTE = [[1, 0.58, 0.29], [0.61, 0.82, 0.64], [0.76, 0.64, 0.85]];
  const START_YAW = -0.82;
  const START_PITCH = 0.71;
  const clamp = (value, low, high) => Math.min(high, Math.max(low, value));
  const indexOf = (i, j) => i * (DIVISIONS + 1) - i * (i - 1) / 2 + j;

  function makeMesh() {
    const vertices = [], triangles = [], boundary = [], coarseFaces = [];
    for (let i = 0; i <= DIVISIONS; i++) {
      for (let j = 0; j <= DIVISIONS - i; j++) {
        // i is the neutral share; j is the contradiction share.
        const n = i / DIVISIONS, c = j / DIVISIONS;
        vertices.push([2 * c + n - 1, FRONT - ROOT3 * n]);
        if (i + j === DIVISIONS) continue;
        const a = indexOf(i, j), b = indexOf(i, j + 1), d = indexOf(i + 1, j);
        triangles.push(a, b, d);
        if (i + j < DIVISIONS - 1) triangles.push(b, indexOf(i + 1, j + 1), d);
        if (i % 2 === 0 && j % 2 === 0 && i + j <= DIVISIONS - 2) {
          const u = indexOf(i, j + 2), v = indexOf(i + 2, j);
          coarseFaces.push([a, u, v]);
          if (i + j <= DIVISIONS - 4) coarseFaces.push([u, indexOf(i + 2, j + 2), v]);
        }
      }
    }
    for (let k = 0; k < DIVISIONS; k++) boundary.push(indexOf(0, k));
    for (let k = 0; k < DIVISIONS; k++) boundary.push(indexOf(k, DIVISIONS - k));
    for (let k = 0; k < DIVISIONS; k++) boundary.push(indexOf(DIVISIONS - k, 0));
    const surfaceCount = vertices.length;
    for (let k = 0; k < boundary.length; k++) {
      const next = (k + 1) % boundary.length;
      triangles.push(boundary[k], surfaceCount + k, boundary[next],
        boundary[next], surfaceCount + k, surfaceCount + next);
      if (k % 2 === 0) {
        const next2 = (k + 2) % boundary.length;
        coarseFaces.push([boundary[k], surfaceCount + k, boundary[next2]],
          [boundary[next2], surfaceCount + k, surfaceCount + next2]);
      }
    }
    return {vertices, boundary, triangles: new Uint16Array(triangles), coarseFaces, surfaceCount};
  }

  function prepareLayer(mesh, shares) {
    const variance = BANDWIDTH * BANDWIDTH;
    const cutoff = 16 * variance;
    const plot = shares.map(([e, n, c]) => {
      const sum = e + n + c;
      return [(c - e) / sum, FRONT - ROOT3 * n / sum, n / sum, c / sum];
    });
    const count = mesh.surfaceCount + mesh.boundary.length;
    const terrain = new Float32Array(count * 3), slopes = new Float32Array(count * 2);
    mesh.vertices.forEach(([x, z], v) => {
      let density = 0, gradientX = 0, gradientZ = 0;
      for (let i = 0; i < plot.length; i++) {
        const dx = plot[i][0] - x, dz = plot[i][1] - z;
        const distance2 = dx * dx + dz * dz;
        if (distance2 > cutoff) continue;
        const weight = Math.exp(-distance2 / (2 * variance));
        density += weight;
        gradientX += dx * weight;
        gradientZ += dz * weight;
      }
      // A common monotone density scale resolves the small ridges while keeping
      // the much denser clusters of identical L1 predictions inside the atlas.
      const relative = density / (14 + density);
      const slopeScale = 1.32 * 1.6 * relative ** 0.6 * 14 / ((14 + density) ** 2 * variance);
      terrain.set([x, 1.32 * relative ** 1.6, z], v * 3);
      slopes.set([gradientX * slopeScale, gradientZ * slopeScale], v * 2);
    });
    mesh.boundary.forEach((v, k) => {
      terrain.set([terrain[v * 3], 0.002, terrain[v * 3 + 2]], (mesh.surfaceCount + k) * 3);
    });

    // Interpolate the same triangles that are rendered, keeping dots on the surface.
    const dots = new Float32Array(plot.length * 3);
    const height = (i, j) => terrain[indexOf(i, j) * 3 + 1];
    plot.forEach(([x, z, n, c], p) => {
      const row = n * DIVISIONS, col = c * DIVISIONS;
      const i = Math.floor(row), j = Math.min(DIVISIONS - i, Math.floor(col));
      const u = row - i, v = col - j;
      let y = height(i, j);
      if (i + j < DIVISIONS) {
        const up = height(i + 1, j), right = height(i, j + 1);
        if (u + v <= 1 || i + j === DIVISIONS - 1) y += u * (up - y) + v * (right - y);
        else y = (1 - v) * up + (1 - u) * right + (u + v - 1) * height(i + 1, j + 1);
      }
      dots.set([x, y + 0.005, z], p * 3);
    });
    return {terrain, slopes, dots};
  }

  function makeFrame(mesh, width, height, yaw, pitch) {
    const ca = Math.cos(yaw), sa = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
    const ux = ca, uz = sa, vx = -sa * sp, vy = -cp, vz = ca * sp;
    let left = Infinity, right = -Infinity, top = Infinity, bottom = -Infinity;
    // The envelope of all readings keeps the ruler and camera fixed during comparisons.
    for (const [x, y, z] of mesh.envelope) {
      const u = ux * x + uz * z, v = vx * x + vy * y + vz * z;
      left = Math.min(left, u); right = Math.max(right, u);
      top = Math.min(top, v); bottom = Math.max(bottom, v);
    }
    const availableX = (width - Math.min(70, width * 0.14)) / (right - left);
    const scale = Math.min(availableX, (height - Math.min(41, height * 0.15)) / (bottom - top));
    // Use the available chart width as a horizontal display scale. Both axes
    // stay fixed between readings, including the denser prediction landscapes.
    const xScale = Math.min(availableX, scale * clamp(width / height * .94, 1, 1.86));
    const tx = width / 2 - (left + right) * xScale / 2;
    const ty = height / 2 - (top + bottom) * scale / 2;
    const depthX = -sa * cp, depthY = sp, depthZ = ca * cp;
    const sx = 2 * xScale / width, sy = -2 * scale / height;
    const matrix = new Float32Array([
      ux * sx, vx * sy, -depthX / 10, 0,
      0, vy * sy, -depthY / 10, 0,
      uz * sx, vz * sy, -depthZ / 10, 0,
      2 * tx / width - 1, 1 - 2 * ty / height, 0, 1
    ]);
    const project = (x, y, z) => [tx + (ux * x + uz * z) * xScale,
      ty + (vx * x + vy * y + vz * z) * scale, depthX * x + depthY * y + depthZ * z];
    return {matrix, project, scale};
  }

  function makeBase() {
    const lines = [], plate = [];
    function line(a, b, color, alpha) { lines.push({a, b, color, alpha}); }
    const brass = [0.66, 0.56, 0.39], graphite = [0.66, 0.64, 0.56];
    // A faint survey grid recedes beyond the plinth.
    for (let i = -11; i <= 11; i++) {
      const d = i * 0.27;
      for (let j = -11; j < 11; j++) {
        const f = j * 0.27, strength = Math.max(0, 1 - Math.hypot(d, f) / 2.85);
        if (strength <= 0) continue;
        line([d, -0.095, f], [d, -0.095, f + 0.27], graphite, strength * 0.18);
        line([f, -0.095, d], [f + 0.27, -0.095, d], graphite, strength * 0.18);
      }
    }
    const floorCount = lines.length;
    const top = CORNERS.map(([x, , z]) => [x * 1.086, -.021, z * 1.086]);
    const under = top.map(([x, , z]) => [x, -.078, z]);
    plate.push({vertices: top, color: [.135, .135, .113]});
    for (let side = 0; side < 3; side++) {
      const next = (side + 1) % 3;
      const edgeColor = side === 2 ? [.102, .095, .079] : [.083, .085, .077];
      plate.push({vertices: [top[side], top[next], under[next]], color: edgeColor},
        {vertices: [under[next], under[side], top[side]], color: edgeColor});
      const a = CORNERS[side], b = CORNERS[(side + 1) % 3];
      for (const [y, expand, alpha] of [[-0.078, 1.086, 0.65], [-0.054, 1.086, 0.32],
        [-0.021, 1.086, 0.80], [-.018, 1.018, 0.63]]) {
        line([a[0] * expand, y, a[2] * expand], [b[0] * expand, y, b[2] * expand], brass, alpha);
      }
      for (let k = 0; k <= 50; k++) {
        const t = k / 50, x = a[0] + (b[0] - a[0]) * t, z = a[2] + (b[2] - a[2]) * t;
        const length = k % 5 === 0 ? 1.078 : 1.052;
        line([x * 1.035, -0.018, z * 1.035], [x * length, -0.018, z * length], brass, 0.79);
      }
      line(top[side], under[side], brass, .75);
    }
    return {lines, floorCount, plate};
  }

  function makeProgram(gl, vs, fs) {
    const program = gl.createProgram();
    for (const [type, source] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]]) {
      const shader = gl.createShader(type);
      gl.shaderSource(shader, source);
      gl.compileShader(shader);
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader));
      gl.attachShader(program, shader);
      gl.deleteShader(shader);
    }
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program));
    return program;
  }

  function gpuRenderer(gl, mesh, base, colors) {
    const derivatives = !!gl.getExtension("OES_standard_derivatives");
    const surfaceProgram = makeProgram(gl, `
      attribute vec3 aPosition, aColor;
      attribute vec2 aSlope;
      uniform mat4 uView;
      uniform mediump float uKind;
      uniform float uDpr;
      varying mediump vec3 vWorld, vColor;
      varying mediump vec2 vSlope;
      void main() {
        vWorld = aPosition; vColor = aColor; vSlope = aSlope;
        gl_Position = uView * vec4(aPosition, 1.);
        if(uKind > 1.5) gl_Position.z -= .0018;
        gl_PointSize = 5.2 * uDpr;
      }`, (derivatives ? "#extension GL_OES_standard_derivatives : enable\n" : "") + `
      precision mediump float;
      varying vec3 vWorld, vColor;
      varying vec2 vSlope;
      uniform float uKind;
      float filament(float coordinate, float width) {
        float nearest = abs(fract(coordinate + .5) - .5);
        ${derivatives ? "float aa = clamp(fwidth(coordinate)*.75, .018, .55);" : "float aa = .065;"}
        return 1. - smoothstep(width-aa*.4, width+aa, nearest);
      }
      void main() {
        if(uKind > 1.5) {
          float r = length(gl_PointCoord - .5) * 2.;
          if(r > 1.) discard;
          float core = 1.-smoothstep(.12,.46,r);
          vec3 ink = mix(vColor, vec3(1.,.972,.842), .57 * core);
          gl_FragColor = vec4(ink, .86 * core + .38 * pow(1.-r, 1.7));
          return;
        }
        float n = clamp((.577350269 - vWorld.z)/1.732050808, 0., 1.);
        float c = clamp((1.-n+vWorld.x)*.5, 0., 1.);
        float e = max(0.,1.-n-c);
        vec3 weights = pow(vec3(e,n,c),vec3(3.));
        weights /= max(.001, weights.x + weights.y + weights.z);
        vec3 tint = weights.x * vec3(1.,.58,.29) + weights.y * vec3(.61,.82,.64)
          + weights.z * vec3(.76,.64,.85);
        vec3 normal = normalize(vec3(-vSlope.x, 1., -vSlope.y));
        float light = .5 + .5 * dot(normal,normalize(vec3(-.6,1.,.55)));
        float h = min(1.,vWorld.y);
        float aboveFloor = smoothstep(.006,.034,vWorld.y);
        float contour = aboveFloor * filament(vWorld.y * 29., .042);
        float major = aboveFloor * filament(vWorld.y * 5.8, .024);
        if(uKind > .5) {
          float posts = max(max(filament(e*60.,.026)*step(.002,e),filament(n*60.,.026)*step(.002,n)),
            filament(c*60.,.026)*step(.002,c));
          vec3 wall = vec3(.046,.049,.044) + tint * (.048 + .055*h + posts*.13 + contour*.105 + major*.075);
          gl_FragColor = vec4(wall,1.);
        } else {
          float wire = max(max(filament(n*60.,.032),filament(c*60.,.032)),filament(e*60.,.032));
          float sheen = pow(light,3.);
          vec3 body = vec3(.027,.031,.028) + tint * (.040+.26*sheen+.13*h);
          body += tint * (contour*(.36+.37*light) + major*.25 + wire*(.08+.11*light));
          gl_FragColor = vec4(body,1.);
        }
      }`);
    const lineProgram = makeProgram(gl, `
      attribute vec3 position;
      attribute vec4 color;
      varying mediump vec4 vColor;
      uniform mat4 uView;
      void main(){ vColor=color; gl_Position=uView*vec4(position,1.); }`, `
      precision mediump float;
      varying vec4 vColor;
      void main(){gl_FragColor=vColor;}`);

    function buffer(data, type = gl.ARRAY_BUFFER, usage = gl.STATIC_DRAW) {
      const b = gl.createBuffer();
      gl.bindBuffer(type, b); gl.bufferData(type, data, usage);
      return b;
    }
    const baseData = new Float32Array(base.lines.length * 14);
    base.lines.forEach(({a, b, color, alpha}, i) => {
      baseData.set([...a, ...color, alpha, ...b, ...color, alpha], i * 14);
    });
    const plateData = new Float32Array(base.plate.flatMap(({vertices, color}) =>
      vertices.flatMap(p => [...p, ...color, 1])));
    const plateBuffer = buffer(plateData);
    const baseBuffer = buffer(baseData), colorBuffer = buffer(colors);
    const idxBuffer = buffer(mesh.triangles, gl.ELEMENT_ARRAY_BUFFER);
    const terrainBuffer = gl.createBuffer(), slopeBuffer = gl.createBuffer(), dotBuffer = gl.createBuffer();
    const attribute = (program, name) => gl.getAttribLocation(program, name);
    const uniform = (program, name) => gl.getUniformLocation(program, name);
    const surface = {pos: attribute(surfaceProgram, "aPosition"), color: attribute(surfaceProgram, "aColor"),
      slope: attribute(surfaceProgram, "aSlope"), view: uniform(surfaceProgram, "uView"),
      kind: uniform(surfaceProgram, "uKind"), dpr: uniform(surfaceProgram, "uDpr")};
    const line = {pos: attribute(lineProgram, "position"), color: attribute(lineProgram, "color"),
      view: uniform(lineProgram, "uView")};
    function bind(loc, buf, size, stride = 0, offset = 0) {
      gl.bindBuffer(gl.ARRAY_BUFFER, buf);
      gl.enableVertexAttribArray(loc);
      gl.vertexAttribPointer(loc, size, gl.FLOAT, false, stride, offset);
    }
    function upload(buf, data) {
      gl.bindBuffer(gl.ARRAY_BUFFER, buf);
      gl.bufferData(gl.ARRAY_BUFFER, data, gl.DYNAMIC_DRAW);
    }
    return function draw(frame, state, dirty, dpr) {
      if (dirty) {
        upload(terrainBuffer, state.terrain);
        upload(slopeBuffer, state.slopes);
        upload(dotBuffer, state.dots);
      }
      gl.viewport(0, 0, gl.drawingBufferWidth, gl.drawingBufferHeight);
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.enable(gl.BLEND);
      gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
      gl.disable(gl.DEPTH_TEST);
      gl.useProgram(lineProgram);
      gl.uniformMatrix4fv(line.view, false, frame.matrix);
      bind(line.pos, baseBuffer, 3, 28); bind(line.color, baseBuffer, 4, 28, 12);
      gl.drawArrays(gl.LINES, 0, base.floorCount * 2);
      gl.enable(gl.DEPTH_TEST);
      bind(line.pos, plateBuffer, 3, 28); bind(line.color, plateBuffer, 4, 28, 12);
      gl.drawArrays(gl.TRIANGLES, 0, plateData.length / 7);
      gl.disable(gl.DEPTH_TEST);
      bind(line.pos, baseBuffer, 3, 28); bind(line.color, baseBuffer, 4, 28, 12);
      gl.drawArrays(gl.LINES, base.floorCount * 2, (base.lines.length - base.floorCount) * 2);
      gl.disableVertexAttribArray(line.pos); gl.disableVertexAttribArray(line.color);
      gl.enable(gl.DEPTH_TEST);
      gl.useProgram(surfaceProgram);
      gl.uniformMatrix4fv(surface.view, false, frame.matrix);
      gl.uniform1f(surface.dpr, dpr);
      gl.disableVertexAttribArray(surface.color); gl.vertexAttrib3f(surface.color, 0, 0, 0);
      bind(surface.pos, terrainBuffer, 3); bind(surface.slope, slopeBuffer, 2);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, idxBuffer);
      const topCount = DIVISIONS * DIVISIONS * 3;
      gl.uniform1f(surface.kind, 1);
      gl.drawElements(gl.TRIANGLES, mesh.triangles.length - topCount, gl.UNSIGNED_SHORT, topCount * 2);
      gl.uniform1f(surface.kind, 0);
      gl.drawElements(gl.TRIANGLES, topCount, gl.UNSIGNED_SHORT, 0);
      gl.disableVertexAttribArray(surface.slope); gl.vertexAttrib2f(surface.slope, 0, 0);
      bind(surface.pos, dotBuffer, 3); bind(surface.color, colorBuffer, 3);
      gl.uniform1f(surface.kind, 2);
      gl.depthMask(false);
      gl.drawArrays(gl.POINTS, 0, state.dots.length / 3);
      gl.depthMask(true);
      gl.disableVertexAttribArray(surface.pos); gl.disableVertexAttribArray(surface.color);
    };
  }

  function canvasRenderer(ctx, mesh, base, colors) {
    const css = (rgb, strength) => `rgb(${rgb.map(v => Math.round(clamp(v * strength, 0, 1) * 255)).join(",")})`;
    return function draw(frame, state, dirty, dpr) {
      const {project} = frame;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, ctx.canvas.width / dpr, ctx.canvas.height / dpr);
      function strokeLine({a, b, color, alpha}) {
        const p = project(...a), q = project(...b);
        ctx.beginPath(); ctx.moveTo(p[0], p[1]); ctx.lineTo(q[0], q[1]);
        ctx.lineWidth = 0.8; ctx.strokeStyle = css(color, 1); ctx.globalAlpha = alpha; ctx.stroke();
      }
      for (let k = 0; k < base.floorCount; k++) strokeLine(base.lines[k]);
      ctx.globalAlpha = 1;
      const plate = base.plate.map(({vertices, color}) => ({p: vertices.map(v => project(...v)), color}));
      plate.sort((a, b) => a.p.reduce((s, v) => s + v[2], 0) - b.p.reduce((s, v) => s + v[2], 0));
      for (const {p, color} of plate) {
        ctx.fillStyle = css(color, 1); ctx.beginPath();
        ctx.moveTo(p[0][0], p[0][1]); ctx.lineTo(p[1][0], p[1][1]); ctx.lineTo(p[2][0], p[2][1]);
        ctx.closePath(); ctx.fill();
      }
      for (let k = base.floorCount; k < base.lines.length; k++) strokeLine(base.lines[k]);
      ctx.globalAlpha = 1;
      const {terrain, slopes, dots} = state, positions = [];
      for (let i = 0; i < terrain.length; i += 3) positions.push(project(terrain[i], terrain[i + 1], terrain[i + 2]));
      const primitives = mesh.coarseFaces.map(face => {
        const depth = face.reduce((s, v) => s + positions[v][2], 0) / 3;
        return {face, depth};
      });
      for (let i = 0; i < dots.length; i += 3) {
        const dot = project(dots[i], dots[i + 1] + 0.009, dots[i + 2]);
        primitives.push({i, dot, depth: dot[2] + 0.015});
      }
      primitives.sort((a, b) => a.depth - b.depth);
      for (const item of primitives) {
        if (item.dot) {
          const c = Array.from(colors.subarray(item.i, item.i + 3), v => v * .68 + .32);
          ctx.fillStyle = css(c, .97); ctx.beginPath();
          ctx.arc(item.dot[0], item.dot[1], 0.95, 0, Math.PI * 2); ctx.fill();
        } else {
          const [a, b, c] = item.face;
          const x = terrain[a * 3], z = terrain[a * 3 + 2], n = (FRONT - z) / ROOT3;
          const w = [(1 - n - x) / 2, n, (1 - n + x) / 2].map(v => Math.max(0, v) ** 3);
          const sum = w[0] + w[1] + w[2];
          const shade = PALETTE[0].map((_, k) => w.reduce((s, v, i) => s + v * PALETTE[i][k], 0) / sum);
          const dx = slopes[a * 2], dz = slopes[a * 2 + 1];
          const light = .5 + .5 * (.6 * dx + 1 - .55 * dz) / (Math.hypot(dx, 1, dz) * 1.29);
          const side = item.face.some(v => v >= mesh.surfaceCount);
          ctx.fillStyle = css(shade, side ? .12 : .10 + .27 * light);
          ctx.strokeStyle = css(shade, side ? .23 : .25 + .42 * light);
          ctx.lineWidth = .58; ctx.beginPath();
          ctx.moveTo(positions[a][0], positions[a][1]); ctx.lineTo(positions[b][0], positions[b][1]);
          ctx.lineTo(positions[c][0], positions[c][1]); ctx.closePath(); ctx.fill(); ctx.stroke();
        }
      }
    };
  }

  window.createTerrain = function createTerrain({canvas, points, labels = [], onFallback = () => {}}) {
    const mesh = makeMesh(), base = makeBase();
    const layers = Object.fromEntries(LAYERS.map(key => [key, prepareLayer(mesh, points[key])]));
    mesh.envelope = mesh.vertices.map(([x, z], i) =>
      [x, Math.max(...LAYERS.map(key => layers[key].terrain[i * 3 + 1])), z]);
    for (const [x, , z] of CORNERS) mesh.envelope.push([x * 1.085, -.078, z * 1.085]);
    const colors = new Float32Array(points.y.length * 3);
    points.y.forEach((split, i) => {
      const top = Math.max(...split);
      const winners = PALETTE.filter((_, j) => split[j] === top);
      colors.set(PALETTE[0].map((_, j) => winners.reduce((s, rgb) => s + rgb[j], 0) / winners.length), i * 3);
    });
    const reduced = window.matchMedia("(prefers-reduced-motion: reduce)");
    let draw, fallbackCanvas = null, gl = null;
    let width = 0, height = 0, dpr = 1, frameRequest = 0;
    let yaw = START_YAW, pitch = START_PITCH, scrollOffset = 0, frame = null;
    let current = "y", state = layers.y, transition = null, dirty = true;
    let drag = null, adjusted = false, visible = true;

    function fallback() {
      if (fallbackCanvas) return;
      const direct = !gl && canvas.getContext("2d");
      fallbackCanvas = direct ? canvas : document.createElement("canvas");
      if (!direct) {
        fallbackCanvas.setAttribute("aria-hidden", "true");
        Object.assign(fallbackCanvas.style, {position: "absolute", inset: "0", width: "100%", height: "100%",
          pointerEvents: "none"});
        canvas.after(fallbackCanvas);
      }
      fallbackCanvas.width = canvas.width;
      fallbackCanvas.height = canvas.height;
      const ctx = direct || fallbackCanvas.getContext("2d");
      draw = ctx ? canvasRenderer(ctx, mesh, base, colors) : () => {};
      state = layers[current]; transition = null; dirty = true;
      onFallback();
    }
    try {
      gl = canvas.getContext("webgl", {alpha: true, antialias: true, depth: true, premultipliedAlpha: true,
        powerPreference: "low-power"});
      if (gl) draw = gpuRenderer(gl, mesh, base, colors);
      else fallback();
    } catch (_) { fallback(); }
    canvas.addEventListener("webglcontextlost", event => {
      event.preventDefault(); fallback(); requestDraw();
    });

    function updateLabels() {
      if (!labels.length || !frame) return;
      CORNERS.forEach(([x, , z], i) => {
        const el = labels[i];
        if (!el) return;
        const anchor = frame.project(x * 1.09, -.035, z * 1.09);
        const center = frame.project(0, -.035, 0);
        const length = Math.hypot(anchor[0] - center[0], anchor[1] - center[1]);
        const dx = (anchor[0] - center[0]) / length, dy = (anchor[1] - center[1]) / length;
        let distance = 0;
        // Keep a rear corner label clear when a ridge rises in front of its base.
        for (let v = 0; v < mesh.surfaceCount * 3; v += 6) {
          const projected = frame.project(state.terrain[v], state.terrain[v + 1], state.terrain[v + 2]);
          const sx = projected[0] - anchor[0], sy = projected[1] - anchor[1];
          if (Math.abs(sx * dy - sy * dx) < 11) distance = Math.max(distance, sx * dx + sy * dy);
        }
        const px = anchor[0] + dx * (distance + 14), py = anchor[1] + dy * (distance + 14);
        el.style.left = clamp(px, 13, width - 13) + "px";
        el.style.top = clamp(py, 13, height - 13) + "px";
      });
    }
    function render(now) {
      frameRequest = 0;
      if (!visible || !width || !height) return;
      if (transition) {
        const t = clamp((now - transition.time) / 760, 0, 1);
        const mix = t * t * (3 - 2 * t);
        if (t >= 1 || reduced.matches) {
          state = layers[current]; transition = null;
        } else {
          for (const key of ["terrain", "slopes", "dots"]) {
            const a = transition.start[key], b = layers[current][key], out = state[key];
            for (let i = 0; i < out.length; i++) out[i] = a[i] + mix * (b[i] - a[i]);
          }
          const lift = .045 * Math.sin(Math.PI * t);
          for (let i = 1; i < state.dots.length; i += 3) state.dots[i] += lift;
        }
        dirty = true;
      }
      if (!frame) frame = makeFrame(mesh, width, height, yaw + scrollOffset, pitch);
      draw(frame, state, dirty, dpr); dirty = false;
      updateLabels();
      if (transition) requestDraw();
    }
    function requestDraw() {
      if (!frameRequest && visible) frameRequest = requestAnimationFrame(render);
    }
    function resize() {
      const box = canvas.getBoundingClientRect();
      width = box.width; height = box.height; dpr = Math.min(window.devicePixelRatio || 1, 2);
      if (!width || !height) return;
      canvas.width = Math.round(width * dpr); canvas.height = Math.round(height * dpr);
      if (fallbackCanvas && fallbackCanvas !== canvas) {
        fallbackCanvas.width = canvas.width; fallbackCanvas.height = canvas.height;
      }
      frame = null; dirty = true; requestDraw();
    }
    function scroll() {
      const offset = reduced.matches || adjusted || !visible ? 0 :
        clamp(-canvas.getBoundingClientRect().top / Math.max(1, height), 0, 1) * .13;
      if (offset !== scrollOffset) { scrollOffset = offset; frame = null; requestDraw(); }
    }
    function orbit(dx, dy) {
      adjusted = true; scrollOffset = 0;
      yaw = (yaw + dx) % (Math.PI * 2); pitch = clamp(pitch + dy, .28, 1.10);
      frame = null; requestDraw();
    }
    function reset() {
      adjusted = false; yaw = START_YAW; pitch = START_PITCH;
      frame = null; scroll(); requestDraw();
    }
    canvas.addEventListener("keydown", e => {
      if (e.altKey || e.ctrlKey || e.metaKey) return;
      const delta = {ArrowLeft: [-.10, 0], ArrowRight: [.10, 0], ArrowUp: [0, .07], ArrowDown: [0, -.07]};
      if (Object.hasOwn(delta, e.key)) { e.preventDefault(); orbit(...delta[e.key]); }
      else if (e.key === "Home") { e.preventDefault(); reset(); }
    });
    // Vertical one-finger gestures remain native page scrolls on phones.
    canvas.style.touchAction = "pan-y";
    canvas.addEventListener("pointerdown", e => {
      if (!e.isPrimary || e.button !== 0) return;
      drag = {id: e.pointerId, x: e.clientX, y: e.clientY};
      canvas.setPointerCapture(e.pointerId);
    });
    canvas.addEventListener("pointermove", e => {
      if (!drag || e.pointerId !== drag.id) return;
      const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
      drag.x = e.clientX; drag.y = e.clientY;
      if (dx || dy) orbit(-dx * .005, dy * .004);
    });
    canvas.addEventListener("lostpointercapture", () => { drag = null; });
    canvas.addEventListener("pointercancel", () => { drag = null; });
    if ("ResizeObserver" in window) new ResizeObserver(resize).observe(canvas);
    else window.addEventListener("resize", resize);
    if ("IntersectionObserver" in window) {
      new IntersectionObserver(([entry]) => {
        visible = entry.isIntersecting;
        if (visible) { scroll(); requestDraw(); }
      }).observe(canvas);
    }
    window.addEventListener("scroll", scroll, {passive: true});
    function motionPreference() {
      if (reduced.matches) { transition = null; state = layers[current]; dirty = true; }
      scroll(); requestDraw();
    }
    if (reduced.addEventListener) reduced.addEventListener("change", motionPreference);
    else reduced.addListener(motionPreference);
    resize();
    return {
      setLayer(key) {
        if (!Object.hasOwn(layers, key) || key === current) return;
        current = key;
        if (reduced.matches || fallbackCanvas || !visible) {
          transition = null; state = layers[key];
        } else {
          transition = {time: performance.now(), start: state};
          state = {terrain: new Float32Array(state.terrain.length), slopes: new Float32Array(state.slopes.length),
            dots: new Float32Array(state.dots.length)};
          for (const k of ["terrain", "slopes", "dots"]) state[k].set(transition.start[k]);
        }
        dirty = true; requestDraw();
      },
      reset
    };
  };
})();
