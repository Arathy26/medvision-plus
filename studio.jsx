import React, { useState, useEffect, useRef } from "react";
import { createRoot } from "react-dom/client";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { startHand, voiceCommand } from "./controls.js";

const names = ["Sagittal", "Coronal", "Axial"];
const demos = {
  paired: "Paired research MRI",
  atlas: "MNI152 · T1 MRI",
  CT: "CT · DICOM slice",
  MR: "MR · DICOM slice",
  100: "Synthetic lesion A",
  101: "Synthetic lesion B",
  102: "Synthetic lesion C",
};
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
async function request(url, options) {
  const res = await fetch(url, options);
  if (!res.ok)
    throw Error(
      (await res.json().catch(() => null))?.detail ||
        "Request failed. Check the local server.",
    );
  return res;
}
function Range({
  label,
  value,
  min,
  max,
  change,
  unit = "",
  disabled = false,
}) {
  return (
    <label className="range">
      <span>
        {label}
        <b>
          {value}
          {unit}
        </b>
      </span>
      <input
        type="range"
        min={min}
        max={max}
        value={value}
        disabled={disabled}
        onChange={(e) => change(+e.target.value)}
      />
    </label>
  );
}
function Plane({
  title,
  scan,
  axis,
  pos,
  active,
  setPlane,
  move,
  zoom,
  brightness,
  contrast,
  mask,
  overlay,
  locked,
}) {
  const ref = useRef(null);
  const [u, v] = [
    [1, 2],
    [0, 2],
    [0, 1],
  ][axis];
  const { shape, spacing, pixels } = scan;
  const w = shape[u],
    h = shape[v],
    ratio = (w * spacing[u]) / (h * spacing[v]);
  const factor = zoom / 100;
  const width = ratio >= 1 ? factor : factor * ratio,
    height = ratio >= 1 ? factor / ratio : factor;
  useEffect(() => {
    const canvas = ref.current,
      ctx = canvas.getContext("2d");
    canvas.width = w;
    canvas.height = h;
    const image = ctx.createImageData(w, h),
      a = image.data;
    const strides = [1, shape[0], shape[0] * shape[1]];
    for (let j = 0; j < h; j++)
      for (let i = 0; i < w; i++) {
        const index =
          pos[axis] * strides[axis] + i * strides[u] + (h - 1 - j) * strides[v];
        const gray = clamp(
          ((pixels[index] - 128) * contrast) / 100 + 128 + brightness,
          0,
          255,
        );
        const offset = (j * w + i) * 4;
        const code = mask?.labels[index] || 0;
        let color = null;
        if (overlay === "ambiguity" && mask) {
          const ambiguous = mask.ambiguity[index] !== 0;
          if (ambiguous) color = [255, 195, 50];
          else if (code & 1) color = [17, 154, 171];
        }
        if (overlay === "difference")
          color = [null, [255, 115, 69], [180, 135, 255], [47, 222, 168]][code];
        if (overlay === "prediction" && code & 1) color = [47, 222, 168];
        if (overlay === "reference" && code & 2) color = [180, 135, 255];
        for (let k = 0; k < 3; k++)
          a[offset + k] = color?.length ? gray * 0.33 + color[k] * 0.67 : gray;
        a[offset + 3] = 255;
      }
    ctx.putImageData(image, 0, 0);
  }, [scan, pos[axis], brightness, contrast, mask, overlay]);
  function pick(e) {
    if (locked) return;
    setPlane(axis);
    const r = ref.current.getBoundingClientRect();
    const x = (e.clientX - r.left) / r.width,
      y = (e.clientY - r.top) / r.height;
    if (x < 0 || y < 0 || x >= 1 || y >= 1) return;
    move(u, Math.floor(x * w));
    move(v, h - 1 - Math.floor(y * h));
  }
  return (
    <section
      className={"view " + (active ? "selected" : "")}
      onClick={() => !locked && setPlane(axis)}
    >
      <div className="caption">
        <b>
          {title ? title + " · " : ""}
          {names[axis]}
        </b>
        <span>
          {pos[axis] + 1} / {shape[axis]}
        </span>
      </div>
      <div className="stage" onClick={pick}>
        <div
          className="image"
          style={{ width: width * 100 + "%", height: height * 100 + "%" }}
        >
          <canvas ref={ref} />
          <i
            className="vx"
            style={{ left: ((pos[u] + 0.5) / w) * 100 + "%" }}
          />
          <i
            className="hy"
            style={{ top: (1 - (pos[v] + 0.5) / h) * 100 + "%" }}
          />
        </div>
      </div>
      <input
        aria-label={names[axis] + " slice"}
        type="range"
        min="0"
        max={shape[axis] - 1}
        value={pos[axis]}
        disabled={locked || shape[axis] === 1}
        onChange={(e) => {
          setPlane(axis);
          move(axis, +e.target.value);
        }}
      />
    </section>
  );
}
function Surface({ scan, level, locked, mask, opacity }) {
  const redraw = useRef(),
    alpha = useRef(opacity);
  alpha.current = opacity;
  useEffect(() => {
    redraw.current?.();
  }, [opacity]);
  const mount = useRef(),
    controls = useRef();
  const [message, setMessage] = useState("");
  useEffect(() => {
    if (controls.current) controls.current.enabled = !locked;
  }, [locked]);
  useEffect(() => {
    const host = mount.current;
    let disposed = false,
      renderer,
      orbit,
      geometry,
      material,
      observer,
      lesionGeo,
      lesionMat;
    setMessage("Building surface…");
    async function build() {
      const data = await (
        await request("/api/" + scan.id + "/mesh?level=" + level)
      ).arrayBuffer();
      if (disposed) return;
      function decode(data) {
        const count = new Uint32Array(data, 0, 1)[0];
        const geometry = new THREE.BufferGeometry();
        geometry.setAttribute(
          "position",
          new THREE.BufferAttribute(new Float32Array(data, 4, count), 3),
        );
        geometry.setIndex(
          new THREE.BufferAttribute(new Uint32Array(data, 4 + count * 4), 1),
        );
        geometry.computeVertexNormals();
        return geometry;
      }
      geometry = decode(data);
      geometry.computeBoundingBox();
      const center = geometry.boundingBox.getCenter(new THREE.Vector3());
      geometry.translate(-center.x, -center.y, -center.z);
      geometry.computeBoundingSphere();
      if (mask?.predicted) {
        const res = await request(
          "/api/" + scan.id + "/segment?format=mesh&threshold=" + mask.cutoff,
        );
        const payload = await res.arrayBuffer();
        if (disposed) return;
        if (payload.byteLength) {
          lesionGeo = decode(payload);
          lesionGeo.translate(-center.x, -center.y, -center.z);
        }
      }
      const scene = new THREE.Scene(),
        camera = new THREE.PerspectiveCamera(38, 1, 0.01, 100);
      renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
      renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
      host.append(renderer.domElement);
      material = new THREE.MeshStandardMaterial({
        color: 0xa0d9d7,
        roughness: 0.68,
        side: THREE.DoubleSide,
      });
      material.transparent = !!mask;
      material.depthWrite = !mask;
      const mesh = new THREE.Mesh(geometry, material);
      if (lesionGeo) {
        lesionMat = new THREE.MeshStandardMaterial({
          color: 0xff6440,
          emissive: 0x902200,
          side: THREE.DoubleSide,
        });
        mesh.add(new THREE.Mesh(lesionGeo, lesionMat));
      }
      mesh.scale.setScalar(1 / geometry.boundingSphere.radius);
      mesh.rotation.x = -Math.PI / 2;
      scene.add(mesh, new THREE.HemisphereLight(0xf5ffff, 0x28415b, 1.2));
      const key = new THREE.DirectionalLight(0xffffff, 2.3);
      key.position.set(3, 4, 3);
      scene.add(key);
      camera.position.set(2, 1, 2.8);
      orbit = new OrbitControls(camera, renderer.domElement);
      controls.current = orbit;
      orbit.enabled = !host.closest("section").classList.contains("locked");
      orbit.enablePan = false;
      orbit.minDistance = 1.3;
      orbit.maxDistance = 8;
      const render = () => {
        material.opacity = mask ? alpha.current / 100 : 1;
        renderer.render(scene, camera);
      };
      redraw.current = render;
      orbit.addEventListener("change", render);
      observer = new ResizeObserver(() => {
        const w = host.clientWidth,
          h = host.clientHeight;
        if (!w || !h) return;
        renderer.setSize(w, h);
        camera.aspect = w / h;
        camera.updateProjectionMatrix();
        render();
      });
      observer.observe(host);
      setMessage("");
    }
    const timer = setTimeout(
      () =>
        build().catch((e) => {
          if (!disposed) setMessage(e.message);
        }),
      180,
    );
    return () => {
      disposed = true;
      redraw.current = null;
      lesionGeo?.dispose();
      lesionMat?.dispose();
      clearTimeout(timer);
      observer?.disconnect();
      orbit?.dispose();
      geometry?.dispose();
      material?.dispose();
      renderer?.dispose();
      host.replaceChildren();
    };
  }, [scan.id, level, mask]);
  return (
    <section className={"view " + (locked ? "locked" : "")}>
      <div className="caption">
        <b>{mask ? "3D reconstruction" : "3D surface"}</b>
        <span>
          {mask
            ? mask.predicted
              ? "Orange · prediction"
              : "No prediction"
            : "Drag to rotate"}
        </span>
      </div>
      <div ref={mount} className="surface" />
      {message && <p className="progress">{message}</p>}
    </section>
  );
}
function Inputs({ dispatch }) {
  const [camera, setCamera] = useState(false),
    [status, setStatus] = useState(""),
    [voice, setVoice] = useState("");
  const video = useRef(),
    latest = useRef(),
    mic = useRef();
  latest.current = dispatch;
  useEffect(() => {
    if (camera)
      return startHand(
        video.current,
        (...args) => latest.current(...args),
        setStatus,
      );
  }, [camera]);
  useEffect(() => () => mic.current?.abort(), []);
  function listen() {
    if (mic.current) {
      mic.current.abort();
      return;
    }
    const Speech = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!Speech) {
      setVoice("Speech unavailable in this browser. Try Chrome.");
      return;
    }
    const session = new Speech();
    mic.current = session;
    session.lang = "en-IN";
    session.onresult = (e) => {
      const text = e.results[0][0].transcript;
      const command = voiceCommand(text);
      if (command) latest.current(...command);
      setVoice(command ? text : "Unknown command · " + text);
    };
    session.onend = () => {
      mic.current = null;
      setVoice((s) => (s === "Listening…" ? "No command heard" : s));
    };
    session.onerror = (e) => setVoice("Speech · " + e.error);
    try {
      session.start();
      setVoice("Listening…");
    } catch {
      mic.current = null;
      setVoice("Microphone unavailable");
    }
  }
  return (
    <>
      <h3>Hands-free controls</h3>
      <div className="row">
        <button
          onClick={() => {
            setStatus("");
            setCamera(!camera);
          }}
        >
          {camera ? "Stop camera" : "Camera"}
        </button>
        <button onClick={listen}>
          {voice === "Listening…" ? "Cancel" : "Voice"}
        </button>
      </div>
      <video hidden={!camera} ref={video} muted playsInline autoPlay />
      <p role="status">
        {status} {voice}
      </p>
      <details>
        <summary>Gestures & voice commands</summary>
        <p>
          Open your hand. Pinch and move sideways for slices, vertically for
          zoom. Hold a fist for one second to toggle freeze.
        </p>
        <p>
          Click Voice for one command. Say “next slice”, “previous slice”, “zoom
          in”, “zoom out”, “sagittal”, “axial”, “coronal”, “freeze”, “unlock” or
          “reset”. Your browser may send audio to a speech service.
        </p>
      </details>
    </>
  );
}
function App() {
  const [scan, setScan] = useState(null),
    [busy, setBusy] = useState(""),
    [error, setError] = useState("");
  const [plane, setPlane] = useState(2),
    [pos, setPos] = useState([0, 0, 0]),
    [zoom, setZoom] = useState(100);
  const [brightness, setBrightness] = useState(0),
    [contrast, setContrast] = useState(100),
    [level, setLevel] = useState(80);
  const [locked, setLocked] = useState(false),
    [mask, setMask] = useState(null),
    [overlay, setOverlay] = useState("difference");
  const [compare, setCompare] = useState(false),
    [opacity, setOpacity] = useState(16),
    [paired, setPaired] = useState(false);
  const [threshold, setThreshold] = useState(50);
  const input = useRef(),
    current = useRef();
  const synthetic = ["paired", "100", "101", "102"].includes(scan?.kind);
  const single = scan?.shape.includes(1);
  function reset(data) {
    setPos(data.shape.map((n) => Math.floor(n / 2)));
    setPlane(data.shape.includes(1) ? data.shape.indexOf(1) : 2);
    setZoom(100);
    setBrightness(0);
    setContrast(100);
    setLevel(80);
    setLocked(false);
  }
  async function load(kind, files) {
    if (busy) return;
    setBusy("Loading volume…");
    setError("");
    try {
      const body = new FormData();
      if (files) for (const f of files) body.append("files", f);
      const res = files
        ? await request("/api/upload", { method: "POST", body })
        : await request("/api/demo/" + kind);
      const data = await res.json();
      data.pixels = new Uint8Array(
        await (await request("/api/" + data.id + "/pixels")).arrayBuffer(),
      );
      reset(data);
      setScan(data);
      setMask(null);
      setCompare(false);
      setOpacity(16);
      setThreshold(50);
      setOverlay("difference");
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy("");
    }
  }
  async function segment() {
    setBusy("Running U-Net…");
    setError("");
    try {
      const r = await request(
        "/api/" + scan.id + "/segment?format=full&threshold=" + threshold / 100,
      );
      const buffer = await r.arrayBuffer();
      const labels = new Uint8Array(buffer, 0, buffer.byteLength / 2),
        ambiguity = new Uint8Array(buffer, buffer.byteLength / 2);
      const stats = JSON.parse(r.headers.get("X-Stats"));
      const [width, height] = scan.shape;
      const center = [0, 0, 0];
      let count = 0;
      labels.forEach((code, index) => {
        if (code & 2) {
          center[0] += index % width;
          center[1] += Math.floor(index / width) % height;
          center[2] += Math.floor(index / (width * height));
          count++;
        }
      });
      if (count && !locked) setPos(center.map((n) => Math.round(n / count)));
      setMask({ labels, ambiguity, ...stats });
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy("");
    }
  }
  function move(axis, n) {
    setPos((prev) =>
      prev.map((p, i) => (i === axis ? clamp(n, 0, scan.shape[i] - 1) : p)),
    );
  }
  function dispatch(command, value) {
    if (!scan || busy) return;
    if (command === "toggle") return setLocked((v) => !v);
    if (command === "freeze") return setLocked(value);
    if (locked) return;
    if (command === "reset") reset(scan);
    if (command === "step")
      setPos((prev) =>
        prev.map((p, i) =>
          i === plane ? clamp(p + value, 0, scan.shape[i] - 1) : p,
        ),
      );
    if (command === "zoom") setZoom((v) => clamp(v + value, 50, 300));
    if (command === "plane" && !single) setPlane(value);
  }
  current.current = dispatch;
  useEffect(() => {
    request("/api/config")
      .then((r) => r.json())
      .then((c) => {
        setPaired(c.paired);
        load(c.paired ? "paired" : "atlas");
      })
      .catch((e) => setError(e.message));
    function key(e) {
      if (
        e.target.matches("button,input,select,summary") ||
        e.ctrlKey ||
        e.metaKey ||
        e.altKey
      )
        return;
      const actions = {
        ArrowRight: ["step", 1],
        ArrowLeft: ["step", -1],
        "+": ["zoom", 10],
        "=": ["zoom", 10],
        "-": ["zoom", -10],
        " ": ["toggle"],
      };
      if (actions[e.key]) {
        e.preventDefault();
        current.current(...actions[e.key]);
      }
    }
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  }, []);
  return (
    <>
      <header>
        <div className="brand">
          <i />
          MedVision
        </div>
        <span>Imaging lab / Research only</span>
        <button
          className="upload"
          disabled={!!busy}
          onClick={() => input.current.click()}
        >
          ↑ &nbsp; Import study
        </button>
        <input
          ref={input}
          type="file"
          multiple
          hidden
          onChange={(e) => {
            if (e.target.files.length) load(null, [...e.target.files]);
            e.target.value = "";
          }}
        />
      </header>
      <main>
        <div className="toolbar">
          <select
            aria-label="Study"
            disabled={!!busy}
            value={scan?.kind || "atlas"}
            onChange={(e) => load(e.target.value)}
          >
            {[
              ...(paired ? ["paired"] : []),
              "atlas",
              "CT",
              "MR",
              "100",
              "101",
              "102",
            ].map((k) => (
              <option key={k} value={k}>
                {demos[k]}
              </option>
            ))}
            {scan && !demos[scan.kind] && (
              <option value={scan.kind}>Imported {scan.kind}</option>
            )}
          </select>
          <span>{scan && scan.shape.join(" × ")} voxels</span>
          <div className="spacer" />
          <button
            disabled={!!busy}
            onClick={() => (synthetic ? segment() : load("101"))}
          >
            {synthetic ? (mask ? "Rerun U-Net" : "Run U-Net") : "Lesion demo"}
          </button>
          <button onClick={() => dispatch("reset")} disabled={locked}>
            Reset view
          </button>
          <button className="accent" onClick={() => dispatch("toggle")}>
            {locked ? "Unlock" : "Freeze"}
          </button>
        </div>
        {(busy || error) && (
          <div role="status" className="notice">
            {busy || error}
          </div>
        )}
        {mask && (
          <div className="summary">
            {["Dice", "IoU", "Predicted", "Reference", "Ambiguous"].map(
              (label, i) => (
                <div key={label}>
                  <span>{label}</span>
                  <strong>
                    {
                      [
                        mask.dice.toFixed(3),
                        mask.iou.toFixed(3),
                        mask.predicted.toFixed(3) + " mL",
                        mask.reference.toFixed(3) + " mL",
                        mask.ambiguous.toLocaleString() + " voxels",
                      ][i]
                    }
                  </strong>
                </div>
              ),
            )}
            <div className="row">
              <button onClick={() => setCompare((v) => !v)}>
                {compare ? "All planes" : "Side by side"}
              </button>
              <a
                className="download"
                href={
                  "/api/" +
                  scan.id +
                  "/segment?format=pdf&threshold=" +
                  mask.cutoff
                }
                download
              >
                Save PDF ↓
              </a>
            </div>
          </div>
        )}
        {scan && (
          <div className="layout">
            <div className={"grid " + (single ? "single" : "")}>
              {mask && compare ? (
                <>
                  <Plane
                    {...{
                      scan,
                      pos,
                      setPlane,
                      move,
                      zoom,
                      brightness,
                      contrast,
                      locked,
                    }}
                    axis={plane}
                    overlay="off"
                    active
                    title="Original"
                  />
                  <Plane
                    {...{
                      scan,
                      pos,
                      setPlane,
                      move,
                      zoom,
                      brightness,
                      contrast,
                      locked,
                      mask,
                    }}
                    axis={plane}
                    title={overlay === "off" ? "prediction" : overlay}
                    overlay={overlay === "off" ? "prediction" : overlay}
                  />
                  <section className="audit">
                    <h3>Full-volume agreement</h3>
                    {[
                      [mask.tp, "Overlap", "green"],
                      [mask.fp, "Extra", "orange"],
                      [mask.fn, "Missed", "violet"],
                    ].map(([n, label, c]) => (
                      <div key={label} className={c}>
                        {label} · {n.toLocaleString()} voxels
                        <div className="scale">
                          <div
                            style={{
                              width:
                                (n * 100) /
                                  Math.max(1, mask.tp + mask.fp + mask.fn) +
                                "%",
                            }}
                          />
                        </div>
                      </div>
                    ))}
                    <p>
                      Both slices share position and zoom. Select a plane below.
                    </p>
                    <div className="row">
                      {names.map((n, i) => (
                        <button
                          disabled={locked}
                          key={n}
                          className={plane === i ? "accent" : ""}
                          onClick={() => setPlane(i)}
                        >
                          {n}
                        </button>
                      ))}
                    </div>
                  </section>
                </>
              ) : (
                (single ? [scan.shape.indexOf(1)] : [2, 0, 1]).map((axis) => (
                  <Plane
                    key={axis}
                    {...{
                      scan,
                      axis,
                      pos,
                      setPlane,
                      move,
                      zoom,
                      brightness,
                      contrast,
                      mask,
                      overlay,
                      locked,
                    }}
                    active={plane === axis}
                  />
                ))
              )}
              {!single && (
                <Surface {...{ scan, level, locked, mask, opacity }} />
              )}
            </div>
            <aside>
              {mask && (
                <>
                  <h3>Layer controls</h3>
                  <Range
                    label="Shell opacity"
                    value={opacity}
                    min={0}
                    max={100}
                    unit="%"
                    change={setOpacity}
                    disabled={locked}
                  />
                  <select
                    aria-label="Overlay"
                    value={overlay}
                    onChange={(e) => setOverlay(e.target.value)}
                  >
                    <option value="difference">Compare masks</option>
                    <option value="prediction">Prediction</option>
                    <option value="reference">Reference</option>
                    <option value="ambiguity">Uncertainty map</option>
                    <option value="off">Hide 2D masks</option>
                  </select>
                  {overlay === "difference" && (
                    <p>
                      <span className="green">● Match</span> &nbsp;{" "}
                      <span className="orange">● Extra</span> &nbsp;{" "}
                      <span className="violet">● Missed</span>
                    </p>
                  )}
                  <p>
                    Amber on the uncertainty map marks scores 0.40–0.60. This is
                    an uncalibrated indicator.
                  </p>
                  <hr />
                </>
              )}
              <h3>Display</h3>
              <Range
                label="Zoom"
                value={zoom}
                min={50}
                max={300}
                change={setZoom}
                unit="%"
                disabled={locked}
              />
              <Range
                label="Brightness"
                value={brightness}
                min={-100}
                max={100}
                change={setBrightness}
                disabled={locked}
              />
              <Range
                label="Contrast"
                value={contrast}
                min={20}
                max={250}
                change={setContrast}
                unit="%"
                disabled={locked}
              />
              {!single && (
                <Range
                  label="Surface threshold"
                  value={level}
                  min={1}
                  max={254}
                  change={setLevel}
                  disabled={locked}
                />
              )}
              <hr />
              <Inputs dispatch={dispatch} />
              <hr />
              <h3>U-Net segmentation</h3>
              {!synthetic ? (
                <>
                  <p>
                    Explore synthetic brain lesions with known reference masks.
                  </p>
                  <button disabled={!!busy} onClick={() => load("100")}>
                    Open lesion demo →
                  </button>
                </>
              ) : (
                <>
                  <p>
                    {scan.kind === "paired"
                      ? "Custom weights · paired case"
                      : "Synthetic case · simulated 1 mm spacing"}
                  </p>
                  <Range
                    label="Probability cutoff"
                    value={threshold}
                    min={5}
                    max={95}
                    unit="%"
                    disabled={!!busy}
                    change={(n) => {
                      setThreshold(n);
                      setMask(null);
                      setCompare(false);
                    }}
                  />
                  <button
                    className="accent"
                    disabled={!!busy}
                    onClick={segment}
                  >
                    Run U-Net
                  </button>
                </>
              )}
            </aside>
          </div>
        )}
        <footer>
          Research only · 3D shell shows an intensity threshold, not a labeled
          brain. Import a de-identified NIfTI file or select all slices of a
          DICOM series.{" "}
          {single
            ? "Single image · load a volume for 3D."
            : "Click a slice to position the crosshair."}
        </footer>
      </main>
    </>
  );
}
createRoot(document.getElementById("root")).render(<App />);
