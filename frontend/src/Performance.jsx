
import {
  BarChart3,
  Target,
  TrendingDown,
  Zap,
  FlaskConical,
  Info
} from "lucide-react";

import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
  Cell
} from "recharts";

import "./Performance.css";

const models = [
  {
    name: "YOLO11",
    mae: 20.80,
    precision: 74.68,
    recall: 29.41,
    f1: 42.20,
    time: 51.77
  },
  {
    name: "YOLO11 + SAHI",
    mae: 13.30,
    precision: 64.97,
    recall: 51.56,
    f1: 57.50,
    time: 125.84
  },
  {
    name: "SkyPeak",
    mae: 6.03,
    precision: 79.64,
    recall: 80.36,
    f1: 80.00,
    time: 26.87
  },
  {
    name: "SkyPeak + SAHI",
    mae: 15.50,
    precision: 59.67,
    recall: 86.40,
    f1: 70.59,
    time: 332.43
  }
];

const categories = [
  {
    name: "Sparse",
    YOLO11: 3.4,
    YOLO_SAHI: 3.3,
    SkyPeak: 1.5,
    SkyPeak_SAHI: 6.9
  },
  {
    name: "Moderate",
    YOLO11: 14.6,
    YOLO_SAHI: 10.6,
    SkyPeak: 4.7,
    SkyPeak_SAHI: 16.4
  },
  {
    name: "Crowded",
    YOLO11: 44.4,
    YOLO_SAHI: 26.0,
    SkyPeak: 11.9,
    SkyPeak_SAHI: 23.2
  }
];

const tooltipStyle = {
  backgroundColor: "#111c2e",
  border: "1px solid #334155",
  borderRadius: "10px",
  color: "#f1f5f9"
};

export default function Performance() {
  return (
    <section className="research-section">

      <div className="research-heading">
        <div className="research-title">
          <FlaskConical size={28} />
          <div>
            <h2>Research & Performance Analytics</h2>
            <p>
              Comparative benchmark across 30 aerial images
            </p>
          </div>
        </div>

        <span className="research-tag">
          EXPERIMENTAL RESULTS
        </span>
      </div>

      {/* RESEARCH METRICS */}

      <div className="research-stats">

        {[
          {
            icon: TrendingDown,
            label: "Counting Error Reduction",
            value: "70.99%",
            detail: "Compared with baseline YOLO11"
          },
          {
            icon: Target,
            label: "Best F1-score",
            value: "80.00%",
            detail: "SkyPeak-11n"
          },
          {
            icon: BarChart3,
            label: "Lowest MAE",
            value: "6.03",
            detail: "Cars per image"
          },
          {
            icon: Zap,
            label: "Average Processing Time",
            value: "26.87 ms",
            detail: "Local GPU benchmark"
          }
        ].map(({ icon: Icon, label, value, detail }) => (
          <div className="research-stat" key={label}>
            <Icon size={23} />
            <p>{label}</p>
            <h3>{value}</h3>
            <small>{detail}</small>
          </div>
        ))}

      </div>

      {/* MODEL COMPARISON CHARTS */}

      <div className="research-charts">

        <div className="research-panel">
          <h3>Detection Performance</h3>
          <p>F1-score — higher is better</p>

          <ResponsiveContainer width="100%" height={290}>
            <BarChart
              data={models}
              margin={{
                top: 15,
                right: 10,
                left: -15,
                bottom: 15
              }}
            >
              <CartesianGrid
                strokeDasharray="3 3"
                stroke="#263449"
                vertical={false}
              />

              <XAxis
                dataKey="name"
                stroke="#94a3b8"
                fontSize={10}
                interval={0}
              />

              <YAxis
                domain={[0, 100]}
                stroke="#94a3b8"
                tickFormatter={v => `${v}%`}
              />

              <Tooltip
                contentStyle={tooltipStyle}
                formatter={v => [`${v}%`, "F1-score"]}
                cursor={{ fill: "#ffffff08" }}
              />

              <Bar
                dataKey="f1"
                radius={[6, 6, 0, 0]}
              >
                {models.map(model => (
                  <Cell
                    key={model.name}
                    fill={
                      model.name === "SkyPeak"
                        ? "#22c55e"
                        : "#0ea5e9"
                    }
                  />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>

        <div className="research-panel">
          <h3>Counting Error Comparison</h3>
          <p>Mean Absolute Error — lower is better</p>

          <ResponsiveContainer width="100%" height={290}>
            <BarChart
              data={models}
              margin={{
                top: 15,
                right: 10,
                left: -15,
                bottom: 15
              }}
            >
              <CartesianGrid
                strokeDasharray="3 3"
                stroke="#263449"
                vertical={false}
              />

              <XAxis
                dataKey="name"
                stroke="#94a3b8"
                fontSize={10}
                interval={0}
              />

              <YAxis stroke="#94a3b8" />

              <Tooltip
                contentStyle={tooltipStyle}
                formatter={v => [v, "MAE"]}
                cursor={{ fill: "#ffffff08" }}
              />

              <Bar
                dataKey="mae"
                radius={[6, 6, 0, 0]}
              >
                {models.map(model => (
                  <Cell
                    key={model.name}
                    fill={
                      model.name === "SkyPeak"
                        ? "#22c55e"
                        : "#f59e0b"
                    }
                  />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>

      </div>

      {/* TRAFFIC CATEGORY ANALYSIS */}

      <div className="research-panel category-panel">
        <h3>Traffic Density Analysis</h3>

        <p>
          Counting error across sparse, moderate
          and crowded aerial scenes
        </p>

        <ResponsiveContainer width="100%" height={320}>
          <BarChart data={categories}>

            <CartesianGrid
              strokeDasharray="3 3"
              stroke="#263449"
              vertical={false}
            />

            <XAxis
              dataKey="name"
              stroke="#94a3b8"
            />

            <YAxis stroke="#94a3b8" />

            <Tooltip
              contentStyle={tooltipStyle}
              cursor={{ fill: "#ffffff08" }}
            />

            <Legend />

            <Bar
              dataKey="YOLO11"
              name="YOLO11"
              fill="#64748b"
              radius={[4, 4, 0, 0]}
            />

            <Bar
              dataKey="YOLO_SAHI"
              name="YOLO11 + SAHI"
              fill="#0ea5e9"
              radius={[4, 4, 0, 0]}
            />

            <Bar
              dataKey="SkyPeak"
              name="SkyPeak"
              fill="#22c55e"
              radius={[4, 4, 0, 0]}
            />

            <Bar
              dataKey="SkyPeak_SAHI"
              name="SkyPeak + SAHI"
              fill="#f59e0b"
              radius={[4, 4, 0, 0]}
            />

          </BarChart>
        </ResponsiveContainer>
      </div>

      {/* COMPLETE BENCHMARK TABLE */}

      <div className="research-panel">
        <h3>Complete Experimental Benchmark</h3>
        <p>Four detection approaches evaluated on the same images</p>

        <div className="research-table-wrap">

          <table className="research-table">

            <thead>
              <tr>
                <th>Model</th>
                <th>Images</th>
                <th>MAE ↓</th>
                <th>Precision ↑</th>
                <th>Recall ↑</th>
                <th>F1-score ↑</th>
                <th>Time (ms) ↓</th>
              </tr>
            </thead>

            <tbody>
              {models.map(model => (
                <tr
                  key={model.name}
                  className={
                    model.name === "SkyPeak"
                      ? "best-model"
                      : ""
                  }
                >
                  <td>
                    {model.name}

                    {model.name === "SkyPeak" && (
                      <span className="best-tag">
                        Recommended
                      </span>
                    )}
                  </td>

                  <td>30</td>
                  <td>{model.mae.toFixed(2)}</td>
                  <td>{model.precision.toFixed(2)}%</td>
                  <td>{model.recall.toFixed(2)}%</td>
                  <td>{model.f1.toFixed(2)}%</td>
                  <td>{model.time.toFixed(2)}</td>
                </tr>
              ))}
            </tbody>

          </table>

        </div>
      </div>

      {/* RESEARCH FINDINGS */}

      <div className="research-findings">

        <div className="research-panel">
          <h3>Key Research Findings</h3>

          <div className="finding">
            <strong>Domain-specific detection</strong>
            <p>
              SkyPeak achieved better overall detection
              and counting performance than general-purpose
              YOLO11 on our benchmark.
            </p>
          </div>

          <div className="finding">
            <strong>Small-object detection trade-off</strong>
            <p>
              SAHI improved recall but introduced additional
              false positives when combined with SkyPeak.
            </p>
          </div>

          <div className="finding">
            <strong>Human-in-the-loop verification</strong>
            <p>
              Users can add missed cars and remove incorrect
              detections to improve the final count.
            </p>
          </div>

        </div>

        <div className="research-panel">
          <h3>Evaluation Methodology</h3>

          <div className="finding">
            <strong>Dataset</strong>
            <p>
              30 selected VisDrone2019-DET validation images.
              Ten images from each traffic density category.
            </p>
          </div>

          <div className="finding">
            <strong>Detection matching</strong>
            <p>
              One-to-one bounding-box matching using
              Intersection over Union (IoU) ≥ 0.5.
            </p>
          </div>

          <div className="finding">
            <strong>Reproducibility</strong>
            <p>
              Fixed random seed, common evaluation images,
              saved CSV results and documented model settings.
            </p>
          </div>

        </div>

      </div>

      {/* LIMITATIONS */}

      <div className="research-note">
        <Info size={23} />

        <div>
          <strong>Benchmark limitations</strong>

          <p>
            These results describe a selected validation
            benchmark, not guaranteed accuracy on unseen
            aerial images. The pretrained model developer
            may have used the same validation dataset.
            Evaluation uses simplified IoU matching rather
            than the official VisDrone ignored-region protocol.
            Processing times depend on hardware and image size.
            Model comparisons include different inference
            resolutions and tile sizes.
          </p>

          <p>
            SkyPeak-11n is a third-party pretrained model
            developed by Polymanius. AeroTraffic AI integrates
            and evaluates existing models rather than claiming
            original model training.
          </p>
        </div>
      </div>

    </section>
  );
}
