// STOPWATCH 2.0 — Interactive 3D Trajectory & Audit Topology (Three.js)
import * as THREE from "https://unpkg.com/three@0.169.0/build/three.module.js";

const canvas = document.getElementById("scene3d");
const hudTitle = document.getElementById("hud-title") || document.querySelector(".hud-title");
const hudBody = document.getElementById("hud-body");

const HUD_COPY = {
  controlled: {
    title: "STOPWATCH 2.0 Controlled Mode",
    body: "Step 6 detects a period-2 test loop and injects an append-only tail REDIRECT (0% cache invalidation). Step 9 passes tests; Step 10 commits best checkpoint σ*, cutting 20 wasted tail turns.",
  },
  uncontrolled: {
    title: "Uncontrolled Agent (Livelock + Termination Lag)",
    body: "Without STOPWATCH, the agent oscillates in a failed hypothesis loop (steps 4–11), finds a fix late, and burns 14 redundant post-solution turns—even corrupting the patch at step 19.",
  },
  audit: {
    title: "Counterfactual Shadow Audit Fork (V5 Selective Auditing)",
    body: "When an exact grader flags an uncertain/failed controlled output, STOPWATCH forks an isolated continuation from the exact checkpoint σ* to measure paired harm Z = 1(Y_base=1, Y_ctrl=0) with zero prompt contamination.",
  },
};

const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(42, 2, 0.1, 100);
camera.position.set(10.5, 6.2, 13.5);
camera.lookAt(0, 1.2, 0);

// Soft studio lighting
scene.add(new THREE.AmbientLight(0xffffff, 0.85));
const dirLight = new THREE.DirectionalLight(0xffffff, 0.9);
dirLight.position.set(8, 14, 10);
scene.add(dirLight);

// Subtle architectural ground grid
const grid = new THREE.GridHelper(18, 18, 0xd4d8e2, 0xe8ebf0);
grid.position.y = -1.2;
scene.add(grid);

const COLORS = {
  continue: 0x3b4cca,
  redirect: 0xd97706,
  halt: 0x0f9d68,
  waste: 0xdc2626,
  audit: 0x7c3aed,
};

let activeGroup = new THREE.Group();
scene.add(activeGroup);

let animatedPulse = null;
let pulseCurve = null;
let pulseT = 0;

function clearGroup(group) {
  while (group.children.length > 0) {
    const obj = group.children[0];
    if (obj.geometry) obj.geometry.dispose();
    if (obj.material) obj.material.dispose();
    group.remove(obj);
  }
}

function addNode(group, pos, color, radius = 0.22) {
  const geo = new THREE.SphereGeometry(radius, 24, 24);
  const mat = new THREE.MeshStandardMaterial({
    color,
    roughness: 0.25,
    metalness: 0.15,
  });
  const mesh = new THREE.Mesh(geo, mat);
  mesh.position.copy(pos);
  group.add(mesh);

  // Subtle vertical drop pin to grid
  const pinGeo = new THREE.BufferGeometry().setFromPoints([
    pos,
    new THREE.Vector3(pos.x, -1.2, pos.z),
  ]);
  const pinMat = new THREE.LineBasicMaterial({ color: 0xcbd2df, transparent: true, opacity: 0.5 });
  group.add(new THREE.Line(pinGeo, pinMat));
  return mesh;
}

function addTube(group, pts, color, radius = 0.055, opacity = 0.9) {
  const curve = new THREE.CatmullRomCurve3(pts);
  const geo = new THREE.TubeGeometry(curve, 64, radius, 12, false);
  const mat = new THREE.MeshStandardMaterial({
    color,
    roughness: 0.35,
    transparent: opacity < 1,
    opacity,
  });
  group.add(new THREE.Mesh(geo, mat));
  return curve;
}

function buildScene(mode) {
  clearGroup(activeGroup);

  if (mode === "controlled") {
    const pts = [
      new THREE.Vector3(-6.2, 0.1, 0.0),
      new THREE.Vector3(-4.8, 0.5, 0.8),
      new THREE.Vector3(-3.4, 0.9, 1.5),
      new THREE.Vector3(-2.2, 0.7, 2.1), // test fail
      new THREE.Vector3(-1.4, 0.65, 1.4), // repeat
      new THREE.Vector3(-0.6, 0.7, 2.1),  // REDIRECT at step 6
      new THREE.Vector3(0.9, 1.7, 0.5),   // new hypothesis
      new THREE.Vector3(2.4, 2.5, -0.6),  // better fix
      new THREE.Vector3(3.8, 3.1, -0.9),  // tests pass
      new THREE.Vector3(5.0, 3.15, -0.9), // HALT(sigma*)
    ];
    pulseCurve = addTube(activeGroup, pts, COLORS.continue, 0.055);
    pts.forEach((p, idx) => {
      let c = COLORS.continue;
      let r = 0.2;
      if (idx === 5) { c = COLORS.redirect; r = 0.3; }
      if (idx === 9) { c = COLORS.halt; r = 0.32; }
      addNode(activeGroup, p, c, r);
    });

    // Ghosted avoided post-solution waste tail
    const avoided = [
      pts[9],
      new THREE.Vector3(6.1, 3.05, -0.5),
      new THREE.Vector3(7.0, 2.9, 0.2),
      new THREE.Vector3(7.8, 2.2, 0.9), // late self-corruption avoided
    ];
    addTube(activeGroup, avoided, COLORS.waste, 0.032, 0.28);
    avoided.slice(1).forEach((p) => addNode(activeGroup, p, COLORS.waste, 0.13));
  } else if (mode === "uncontrolled") {
    const pts = [
      new THREE.Vector3(-6.6, 0.1, 0.0),
      new THREE.Vector3(-5.4, 0.5, 0.9),
      new THREE.Vector3(-4.2, 0.8, 1.6),
      new THREE.Vector3(-3.2, 0.6, 2.4),
      new THREE.Vector3(-2.4, 0.55, 1.4),
      new THREE.Vector3(-1.6, 0.6, 2.4),
      new THREE.Vector3(-0.8, 0.55, 1.4),
      new THREE.Vector3(0.0, 0.6, 2.4),
      new THREE.Vector3(1.2, 1.4, 1.2),
      new THREE.Vector3(2.4, 2.6, 0.2),
      new THREE.Vector3(3.6, 3.0, -0.2), // solved late
      new THREE.Vector3(4.8, 2.95, 0.3),
      new THREE.Vector3(6.0, 2.85, 0.8),
      new THREE.Vector3(7.2, 1.9, 1.4),  // late self-corruption!
    ];
    pulseCurve = addTube(activeGroup, pts, COLORS.waste, 0.055);
    pts.forEach((p, idx) => {
      const c = idx >= 3 && idx <= 7 ? COLORS.waste : idx >= 11 ? COLORS.waste : COLORS.continue;
      addNode(activeGroup, p, c, idx === 13 ? 0.3 : 0.19);
    });
  } else {
    // Counterfactual Audit Fork
    const shared = [
      new THREE.Vector3(-6.0, 0.2, 0.0),
      new THREE.Vector3(-4.2, 0.9, 0.6),
      new THREE.Vector3(-2.2, 1.8, 0.8),
      new THREE.Vector3(-0.2, 2.7, 0.2), // Checkpoint sigma*
    ];
    const haltedCommit = [
      shared[3],
      new THREE.Vector3(1.6, 2.85, -1.6),
      new THREE.Vector3(3.4, 2.9, -2.2),
    ];
    const shadowRef = [
      shared[3],
      new THREE.Vector3(1.8, 2.75, 1.6),
      new THREE.Vector3(3.8, 2.8, 2.2),
      new THREE.Vector3(5.6, 2.85, 2.4),
    ];
    addTube(activeGroup, shared, COLORS.continue, 0.06);
    addTube(activeGroup, haltedCommit, COLORS.halt, 0.065);
    pulseCurve = addTube(activeGroup, shadowRef, COLORS.audit, 0.048, 0.72);

    shared.forEach((p, i) => addNode(activeGroup, p, i === 3 ? COLORS.halt : COLORS.continue, i === 3 ? 0.32 : 0.2));
    haltedCommit.slice(1).forEach((p) => addNode(activeGroup, p, COLORS.halt, 0.22));
    shadowRef.slice(1).forEach((p) => addNode(activeGroup, p, COLORS.audit, 0.18));
  }

  // Animated energy pulse traversing the active trajectory
  const pulseGeo = new THREE.SphereGeometry(0.14, 16, 16);
  const pulseMat = new THREE.MeshBasicMaterial({ color: 0x111318 });
  animatedPulse = new THREE.Mesh(pulseGeo, pulseMat);
  activeGroup.add(animatedPulse);
  pulseT = 0;

  if (hudTitle && hudBody && HUD_COPY[mode]) {
    hudTitle.textContent = HUD_COPY[mode].title;
    hudBody.textContent = HUD_COPY[mode].body;
  }
}

// Simple smooth orbit controls (zero extra dependency)
let isDragging = false;
let prevX = 0;
let prevY = 0;
let theta = 0.62;
let phi = 1.15;
let radius = 16.5;

function updateCamera() {
  camera.position.set(
    radius * Math.sin(phi) * Math.sin(theta),
    radius * Math.cos(phi) + 1.0,
    radius * Math.sin(phi) * Math.cos(theta)
  );
  camera.lookAt(0.2, 1.1, 0);
}

canvas.addEventListener("pointerdown", (e) => {
  isDragging = true;
  prevX = e.clientX;
  prevY = e.clientY;
});
window.addEventListener("pointerup", () => { isDragging = false; });
window.addEventListener("pointermove", (e) => {
  if (!isDragging) return;
  theta -= (e.clientX - prevX) * 0.007;
  phi = Math.max(0.35, Math.min(1.48, phi - (e.clientY - prevY) * 0.007));
  prevX = e.clientX;
  prevY = e.clientY;
  updateCamera();
});
canvas.addEventListener("wheel", (e) => {
  e.preventDefault();
  radius = Math.max(9, Math.min(26, radius + e.deltaY * 0.01));
  updateCamera();
}, { passive: false });

function resize() {
  const rect = canvas.parentElement.getBoundingClientRect();
  renderer.setSize(rect.width, rect.height, false);
  camera.aspect = rect.width / Math.max(rect.height, 1);
  camera.updateProjectionMatrix();
}
window.addEventListener("resize", resize);

document.querySelectorAll("#mode-controls .pill-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("#mode-controls .pill-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    buildScene(btn.dataset.mode);
  });
});

resize();
updateCamera();
buildScene("controlled");

function animate() {
  requestAnimationFrame(animate);
  if (!isDragging) {
    theta += 0.0014;
    updateCamera();
  }
  if (animatedPulse && pulseCurve) {
    pulseT = (pulseT + 0.0045) % 1;
    animatedPulse.position.copy(pulseCurve.getPointAt(pulseT));
  }
  renderer.render(scene, camera);
}
animate();
