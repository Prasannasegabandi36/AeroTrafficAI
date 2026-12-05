
import { useState, useRef, useEffect } from "react";
import {
  ScanLine,
  Upload,
  Trash2,
  Plus,
  Download,
  RotateCcw,
  Layers,
  CarFront,
  Image,
  ZoomIn,
  ZoomOut,
  LoaderCircle,
  ShieldCheck
} from "lucide-react";

import "./App.css";
import CarIllustration from "./CarIllustration";

const API = import.meta.env.VITE_API_URL
  || "http://127.0.0.1:8000";

const SAMPLE_IMAGE =
  `${import.meta.env.BASE_URL}assets/sample-traffic.jpg`;

const MODEL_INFO = {
  smart:
    "Aerial-specific pretrained detector. Best overall counting and F1 performance in our 30-image benchmark.",

  standard:
    "General-purpose YOLO11 baseline for standard car detection.",

  enhanced:
    "YOLO11 with overlapping image tiles to improve small-object visibility.",

  aerial_sahi:
    "Aerial-specific model with image tiling. Higher benchmark recall, but may introduce additional false positives."
};

export default function App() {

  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState("");
  const [mode, setMode] = useState("smart");
  const [result, setResult] = useState(null);
  const [boxes, setBoxes] = useState([]);
  const [loading, setLoading] = useState(false);
  const [sampleLoading, setSampleLoading] = useState(false);
  const [error, setError] = useState("");
  const [tool, setTool] = useState("select");
  const [heatmap, setHeatmap] = useState(false);
  const [draft, setDraft] = useState(null);
  const [zoom, setZoom] = useState(1);
  const [dragging, setDragging] = useState(false);

  const svgRef = useRef(null);
  const startPoint = useRef(null);
  const fileInputRef = useRef(null);
  const sampleRequest = useRef(false);

  const busy = loading || sampleLoading;

  useEffect(() => {
    return () => {
      if (preview) {
        URL.revokeObjectURL(preview);
      }
    };
  }, [preview]);

  // ==================================
  // IMAGE SELECTION
  // ==================================

  function selectFile(selected) {

    if (!selected || loading) return;

    if (
      !["image/jpeg", "image/png", "image/webp"]
        .includes(selected.type)
    ) {
      setError(
        "Please upload a JPG, PNG or WEBP image."
      );
      return;
    }

    if (selected.size > 10 * 1024 * 1024) {
      setError(
        "Image must be smaller than 10 MB."
      );
      return;
    }

    setFile(selected);
    setPreview(URL.createObjectURL(selected));
    setResult(null);
    setBoxes([]);
    setError("");
    setDraft(null);
    setTool("select");
    setHeatmap(false);
    setZoom(1);

    startPoint.current = null;
  }

  // ==================================
  // SAMPLE IMAGE
  // ==================================

  async function loadSample() {

    if (busy || sampleRequest.current) return;

    sampleRequest.current = true;
    setSampleLoading(true);
    setError("");

    try {

      const response = await fetch(SAMPLE_IMAGE);

      if (!response.ok) {
        throw new Error(
          "Sample image not found in public/assets."
        );
      }

      const blob = await response.blob();

      if (!blob.type.startsWith("image/")) {
        throw new Error(
          "The sample file is not a valid image."
        );
      }

      const sampleFile = new File(
        [blob],
        "sample-traffic.png",
        { type: "image/png" }
      );

      selectFile(sampleFile);

    } catch (err) {

      setError(err.message);

    } finally {

      sampleRequest.current = false;
      setSampleLoading(false);

    }
  }

  // ==================================
  // AI DETECTION
  // ==================================

  async function analyze() {

    if (!file || busy) return;

    setLoading(true);
    setError("");
    setResult(null);
    setBoxes([]);
    setDraft(null);
    setHeatmap(false);
    setZoom(1);

    startPoint.current = null;

    const form = new FormData();

    form.append("file", file);
    form.append("mode", mode);

    try {

      const response = await fetch(
        `${API}/detect`,
        {
          method: "POST",
          body: form
        }
      );

      const data = await response.json();

      if (!response.ok) {

        throw new Error(
          typeof data.detail === "string"
            ? data.detail
            : "Detection failed."
        );

      }

      if (!Array.isArray(data.detections)) {
        throw new Error(
          "Invalid detection response."
        );
      }

      setResult(data);
      setBoxes(data.detections);
      setTool("select");

    } catch (err) {

      setError(
        err.message === "Failed to fetch"
          ? "Cannot connect to backend. Check port 8000."
          : err.message
      );

    } finally {

      setLoading(false);

    }
  }

  // ==================================
  // MANUAL BOUNDING BOX CORRECTION
  // ==================================

  function getPoint(event) {

    const rect =
      svgRef.current.getBoundingClientRect();

    return {

      x: Math.max(
        0,
        Math.min(
          result.image_width,
          (event.clientX - rect.left)
          * result.image_width / rect.width
        )
      ),

      y: Math.max(
        0,
        Math.min(
          result.image_height,
          (event.clientY - rect.top)
          * result.image_height / rect.height
        )
      )

    };
  }

  function pointerDown(event) {

    if (tool !== "add" || !result) return;

    if (!event.isPrimary || event.button !== 0) {
      return;
    }

    const point = getPoint(event);

    startPoint.current = point;

    event.currentTarget.setPointerCapture(
      event.pointerId
    );

    setDraft([
      point.x,
      point.y,
      point.x,
      point.y
    ]);
  }

  function pointerMove(event) {

    if (!startPoint.current) return;

    const point = getPoint(event);
    const start = startPoint.current;

    setDraft([

      Math.min(start.x, point.x),
      Math.min(start.y, point.y),

      Math.max(start.x, point.x),
      Math.max(start.y, point.y)

    ]);
  }

  function pointerUp(event) {

    if (!startPoint.current) return;

    const point = getPoint(event);
    const start = startPoint.current;

    const bbox = [

      Math.min(start.x, point.x),
      Math.min(start.y, point.y),

      Math.max(start.x, point.x),
      Math.max(start.y, point.y)

    ];

    if (
      bbox[2] - bbox[0] > 3 &&
      bbox[3] - bbox[1] > 3
    ) {

      setBoxes(previous => [

        ...previous,

        {
          id: `manual-${Date.now()}-${Math.random()}`,
          bbox,
          confidence: null,
          label: "car",
          manual: true,
          needs_review: false
        }

      ]);
    }

    startPoint.current = null;
    setDraft(null);
  }

  function cancelDrawing() {

    startPoint.current = null;
    setDraft(null);

  }

  function removeBox(id) {

    setBoxes(previous =>
      previous.filter(box => box.id !== id)
    );

  }

  function resetDetections() {

    if (!result) return;

    setBoxes(result.detections);
    setTool("select");
    setDraft(null);
    setHeatmap(false);
    setZoom(1);

    startPoint.current = null;

  }

  // ==================================
  // EXPORT JSON REPORT
  // ==================================

  function exportReport() {

    if (!result) return;

    const report = {

      project: "AeroTraffic AI",

      image: file.name,

      mode: result.mode,

      method: result.method,

      reason: result.reason,

      original_count: result.car_count,

      corrected_count: boxes.length,

      manually_added: boxes.filter(
        box => box.manual
      ).length,

      removed_detections:
        result.detections.filter(
          original =>
            !boxes.some(
              box => box.id === original.id
            )
        ).length,

      processing_time: result.processing_time,

      image_width: result.image_width,

      image_height: result.image_height,

      original_detections: result.detections,

      corrected_detections: boxes

    };

    const blob = new Blob(
      [JSON.stringify(report, null, 2)],
      { type: "application/json" }
    );

    const url = URL.createObjectURL(blob);

    const link = document.createElement("a");

    link.href = url;
    link.download = "aerotraffic-report.json";

    document.body.appendChild(link);

    link.click();
    link.remove();

    setTimeout(
      () => URL.revokeObjectURL(url),
      1000
    );
  }

  const reviewCount = boxes.filter(
    box => box.needs_review
  ).length;

  const statistics = [

    {
      type: "detected",
      className: "detected-card",
      category: "AI DETECTION",
      value: result?.car_count ?? "—",
      title: "Detected Cars",
      description: "AI vehicle recognition"
    },

    {
      type: "corrected",
      className: "corrected-card",
      category: "HUMAN VERIFICATION",
      value: result ? boxes.length : "—",
      title: "Corrected Count",
      description: "Human-assisted correction"
    },

    {
      type: "review",
      className: "review-card",
      category: "QUALITY CONTROL",
      value: result ? reviewCount : "—",
      title: "Needs Review",
      description: "Low-confidence detections"
    },

    {
      type: "speed",
      className: "speed-card",
      category: "AI PERFORMANCE",
      value: result
        ? `${result.processing_time}s`
        : "—",
      title: "Processing Time",
      description: "AI analysis duration"
    }

  ];

  return (

    <div className="app">

      {/* HEADER */}

      <header className="header">

        <div className="brand">

          <div className="brand-logo">
            <CarFront size={29} />
          </div>

          <div>

            <h1>
              AeroTraffic <span>AI</span>
            </h1>

            <p>Aerial Traffic Intelligence</p>

          </div>

        </div>

        <span className="tag">
          UDBHAV 2026
        </span>

      </header>

      {/* HERO SECTION */}

      <section
        className="hero"
        style={{
          "--hero-image": `url("${SAMPLE_IMAGE}")`
        }}
      >

        <span className="eyebrow">
          COMPUTER VISION / SMART MOBILITY
        </span>

        <h2>
          Intelligence <br />
          <span>from above.</span>
        </h2>

        <p>
          Transform aerial imagery into intelligent
          traffic insights with AI-powered car detection
          and human-assisted verification.
        </p>

        <div className="hero-actions">

          <button
            className="primary"
            disabled={busy}
            onClick={() =>
              fileInputRef.current?.click()
            }
          >

            <Upload size={18} />

            Upload Image

          </button>

          <button
            className="hero-sample"
            onClick={loadSample}
            disabled={busy}
          >

            <Image size={18} />

            {sampleLoading
              ? "Loading..."
              : "Try Sample Image"}

          </button>

        </div>

        <div className="hero-features">

          <span>
            <ScanLine size={15} />
            AI Detection
          </span>

          <span>
            <ShieldCheck size={15} />
            Human Verification
          </span>

          <span>
            <Layers size={15} />
            Traffic Visualization
          </span>

        </div>

      </section>

      {/* COLOURFUL AUTOMOTIVE CARDS */}

      <div className="stats automotive-stats">

        {statistics.map(stat => (

          <div
            className={`auto-stat ${stat.className}`}
            key={stat.type}
          >

            <CarIllustration type={stat.type} />

            <div className="auto-stat-content">

              <span className="stat-category">
                {stat.category}
              </span>

              <h3>{stat.value}</h3>

              <h4>{stat.title}</h4>

              <p>{stat.description}</p>

            </div>

          </div>

        ))}

      </div>

      {/* MAIN WORKSPACE */}

      <main className="workspace">

        {/* ANALYSIS SETTINGS */}

        <aside className="panel controls">

          <h3>Analysis settings</h3>

          <label

            className={
              `upload ${dragging ? "dragging" : ""}`
            }

            onDragOver={event => {

              event.preventDefault();

              if (!busy) {
                setDragging(true);
              }

            }}

            onDragLeave={() =>
              setDragging(false)
            }

            onDrop={event => {

              event.preventDefault();
              setDragging(false);

              if (!busy) {
                selectFile(
                  event.dataTransfer.files[0]
                );
              }

            }}

          >

            <Upload size={32} />

            <strong>
              Upload aerial image
            </strong>

            <small>
              Drag and drop or click to browse
            </small>

            <small>
              JPG, PNG, WEBP · Max 10 MB
            </small>

            <input

              ref={fileInputRef}

              type="file"

              accept="image/jpeg,image/png,image/webp"

              disabled={busy}

              onChange={event => {

                selectFile(event.target.files[0]);

                event.target.value = "";

              }}

            />

          </label>

          {/* SAMPLE IMAGE BUTTON */}

          <button

            type="button"

            className="sample-button"

            onClick={loadSample}

            disabled={busy}

          >

            <CarIllustration type="detected" />

            <span>

              <strong>

                {sampleLoading
                  ? "Loading sample..."
                  : "Try Sample Image"}

              </strong>

              <small>
                Explore an aerial traffic scene
              </small>

            </span>

          </button>

          {file && (

            <p className="filename">
              {file.name}
            </p>

          )}

          {/* MODEL SELECTION */}

          <label htmlFor="mode">
            Detection mode
          </label>

          <select

            id="mode"

            value={mode}

            disabled={busy}

            onChange={event =>
              setMode(event.target.value)
            }

          >

            <option value="smart">
              Recommended — SkyPeak
            </option>

            <option value="standard">
              Standard YOLO11
            </option>

            <option value="enhanced">
              YOLO11 + SAHI
            </option>

            <option value="aerial_sahi">
              SkyPeak + SAHI
            </option>

          </select>

          <div className="explanation">

            <h4>Model information</h4>

            <p>{MODEL_INFO[mode]}</p>

          </div>

          {/* ANALYZE BUTTON */}

          <button

            className="primary analyze-button"

            onClick={analyze}

            disabled={!file || busy}

          >

            {loading ? (

              <LoaderCircle
                size={19}
                className="spinner"
              />

            ) : (

              <ScanLine size={19} />

            )}

            {loading
              ? "Analyzing image..."
              : "Analyze Traffic"}

          </button>

          {error && (

            <p className="error" role="alert">
              {error}
            </p>

          )}

          {result && (

            <div className="explanation">

              <h4>Detection method</h4>

              <strong>{result.method}</strong>

              <p>{result.reason}</p>

            </div>

          )}

        </aside>

        {/* AERIAL IMAGE VIEWER */}

        <section className="panel viewer">

          <div className="panel-heading">

            <h3>Aerial image analysis</h3>

            <span
              className="workspace-status"
              role="status"
            >

              {loading
                ? "Processing..."
                : result
                  ? "Analysis complete"
                  : preview
                    ? "Image ready"
                    : "Workspace"}

            </span>

          </div>

          {preview ? (

            <div className="image-scroll">

              <div

                className="image-stage"

                style={{
                  width: `${zoom * 100}%`
                }}

              >

                <img

                  src={preview}

                  alt="Uploaded aerial traffic scene"

                  draggable={false}

                />

                {/* LOADING ANIMATION */}

                {loading && (

                  <div className="analysis-loading">

                    <div className="scan-animation" />

                    <div className="loading-message">

                      <LoaderCircle
                        size={30}
                        className="spinner"
                      />

                      <strong>
                        Analyzing aerial imagery
                      </strong>

                      <small>
                        Detecting and counting cars...
                      </small>

                    </div>

                  </div>

                )}

                {/* DETECTION OVERLAY */}

                {result && (

                  <svg

                    ref={svgRef}

                    className={`overlay ${tool}`}

                    viewBox={`0 0 ${result.image_width} ${result.image_height}`}

                    preserveAspectRatio="none"

                    onPointerDown={pointerDown}

                    onPointerMove={pointerMove}

                    onPointerUp={pointerUp}

                    onPointerCancel={cancelDrawing}

                  >

                    <defs>

                      <radialGradient id="heat">

                        <stop
                          offset="0%"
                          stopColor="#ef4444"
                          stopOpacity="0.7"
                        />

                        <stop
                          offset="60%"
                          stopColor="#facc15"
                          stopOpacity="0.35"
                        />

                        <stop
                          offset="100%"
                          stopColor="#facc15"
                          stopOpacity="0"
                        />

                      </radialGradient>

                    </defs>

                    {/* HEATMAP */}

                    {heatmap && boxes.map(box => (

                      <circle

                        key={`heat-${box.id}`}

                        cx={
                          (box.bbox[0] + box.bbox[2]) / 2
                        }

                        cy={
                          (box.bbox[1] + box.bbox[3]) / 2
                        }

                        r={result.image_width * 0.035}

                        fill="url(#heat)"

                        pointerEvents="none"

                      />

                    ))}

                    {/* CAR BOUNDING BOXES */}

                    {boxes.map(box => {

                      const [x1, y1, x2, y2] =
                        box.bbox;

                      const color = box.manual
                        ? "#38bdf8"
                        : box.needs_review
                          ? "#facc15"
                          : "#22c55e";

                      return (

                        <g key={box.id}>

                          <rect

                            x={x1}

                            y={y1}

                            width={x2 - x1}

                            height={y2 - y1}

                            fill="transparent"

                            stroke={color}

                            strokeWidth="2"

                            vectorEffect="non-scaling-stroke"

                            onClick={() => {

                              if (tool === "remove") {
                                removeBox(box.id);
                              }

                            }}

                          />

                          <text

                            x={x1}

                            y={Math.max(12, y1 - 4)}

                            fill={color}

                            fontSize={
                              result.image_width / 85
                            }

                            fontWeight="bold"

                            stroke="#08111d"

                            strokeWidth={
                              result.image_width / 650
                            }

                            paintOrder="stroke"

                            pointerEvents="none"

                          >

                            {box.manual
                              ? "Manual"
                              : `${Math.round(
                                  box.confidence * 100
                                )}%`}

                          </text>

                        </g>

                      );

                    })}

                    {/* MANUAL DRAWING */}

                    {draft && (

                      <rect

                        x={draft[0]}

                        y={draft[1]}

                        width={draft[2] - draft[0]}

                        height={draft[3] - draft[1]}

                        fill="#38bdf833"

                        stroke="#38bdf8"

                        strokeWidth="2"

                        vectorEffect="non-scaling-stroke"

                        pointerEvents="none"

                      />

                    )}

                  </svg>

                )}

              </div>

            </div>

          ) : (

            <div className="empty">

              <div className="empty-icon">

                <CarFront size={55} />

              </div>

              <h3>Ready to analyze traffic</h3>

              <p>
                Upload an aerial image or try our
                sample to begin AI analysis.
              </p>

              <button

                className="empty-sample"

                onClick={loadSample}

                disabled={busy}

              >

                <Image size={17} />

                Try Sample Image

              </button>

            </div>

          )}

          {/* ZOOM CONTROLS */}

          {preview && !loading && (

            <div className="zoom-controls">

              <button

                title="Zoom out"

                aria-label="Zoom out"

                disabled={zoom <= 1}

                onClick={() =>
                  setZoom(previous =>
                    Math.max(1, previous - 0.25)
                  )
                }

              >

                <ZoomOut size={17} />

              </button>

              <span>
                {Math.round(zoom * 100)}%
              </span>

              <button

                title="Zoom in"

                aria-label="Zoom in"

                disabled={zoom >= 3}

                onClick={() =>
                  setZoom(previous =>
                    Math.min(3, previous + 0.25)
                  )
                }

              >

                <ZoomIn size={17} />

              </button>

              <button onClick={() => setZoom(1)}>

                Fit image

              </button>

            </div>

          )}

          {/* MANUAL CORRECTION TOOLBAR */}

          {result && (

            <>

              <div className="toolbar">

                <button

                  className={
                    tool === "add" ? "active" : ""
                  }

                  aria-pressed={tool === "add"}

                  onClick={() => {

                    cancelDrawing();

                    setTool(
                      tool === "add"
                        ? "select"
                        : "add"
                    );

                  }}

                >

                  <Plus size={17} />

                  Add car

                </button>

                <button

                  className={
                    tool === "remove" ? "active" : ""
                  }

                  aria-pressed={tool === "remove"}

                  onClick={() => {

                    cancelDrawing();

                    setTool(
                      tool === "remove"
                        ? "select"
                        : "remove"
                    );

                  }}

                >

                  <Trash2 size={17} />

                  Remove

                </button>

                <button

                  className={heatmap ? "active" : ""}

                  aria-pressed={heatmap}

                  onClick={() =>
                    setHeatmap(!heatmap)
                  }

                >

                  <Layers size={17} />

                  Heatmap

                </button>

                <button onClick={resetDetections}>

                  <RotateCcw size={17} />

                  Reset

                </button>

                <button onClick={exportReport}>

                  <Download size={17} />

                  Export

                </button>

              </div>

              <p className="hint">

                {tool === "add"
                  ? "Click and drag around a missed car."
                  : tool === "remove"
                    ? "Click an incorrect box to remove it."
                    : "Select a correction tool to edit detections."}

              </p>

              <div className="legend">

                <span className="green">
                  ● Above review threshold
                </span>

                <span className="yellow">
                  ● Needs review
                </span>

                <span className="blue">
                  ● Manually added
                </span>

              </div>

              {heatmap && (

                <p className="hint">

                  Heatmap shows vehicle concentration
                  in image coordinates, not measured
                  road density.

                </p>

              )}

            </>

          )}

        </section>

      </main>

      {/* DETECTION DETAILS */}

      {result && (

        <section className="panel detections">

          <div className="panel-heading">

            <h3>Detection details</h3>

            <span className="workspace-status">
              {boxes.length} cars
            </span>

          </div>

          <div className="table-wrap">

            <table>

              <thead>

                <tr>

                  <th>Car</th>

                  <th>Confidence</th>

                  <th>Status</th>

                  <th>Action</th>

                </tr>

              </thead>

              <tbody>

                {boxes.map((box, index) => (

                  <tr key={box.id}>

                    <td>

                      <span className="table-car">

                        <CarFront size={16} />

                        Car {index + 1}

                      </span>

                    </td>

                    <td>

                      {box.manual
                        ? "Manual"
                        : `${(
                            box.confidence * 100
                          ).toFixed(1)}%`}

                    </td>

                    <td>

                      <span

                        className={
                          `status-pill ${
                            box.manual
                              ? "blue"
                              : box.needs_review
                                ? "yellow"
                                : "green"
                          }`
                        }

                      >

                        {box.manual
                          ? "Manually added"
                          : box.needs_review
                            ? "Needs review"
                            : "Above review threshold"}

                      </span>

                    </td>

                    <td>

                      <button
                        onClick={() =>
                          removeBox(box.id)
                        }
                      >

                        <Trash2 size={15} />

                        Remove

                      </button>

                    </td>

                  </tr>

                ))}

                {boxes.length === 0 && (

                  <tr>

                    <td colSpan={4}>
                      No car detections remaining.
                    </td>

                  </tr>

                )}

              </tbody>

            </table>

          </div>

        </section>

      )}

      {/* FOOTER */}

      <footer>

        <div className="footer-brand">

          <CarFront size={20} />

          <strong>AeroTraffic AI</strong>

        </div>

        <p>
          YOLO11 · SkyPeak-11n · SAHI ·
          Human-in-the-loop AI
        </p>

        <p>
          SkyPeak-11n pretrained model by Polymanius.
          Sample imagery from VisDrone2019-DET.
          Noncommercial academic prototype.
        </p>

        <span>Built for Udbhav 2026</span>

      </footer>

    </div>

  );
}
