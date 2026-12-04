import type { ExperimentsData } from "../types";

interface ComparisonBarChartProps {
  rows: ExperimentsData["vn_comparison"];
  metric: "iou" | "f1" | "recall" | "precision";
}

export function ComparisonBarChart({ rows, metric }: ComparisonBarChartProps) {
  const width = 680;
  const rowHeight = 56;
  const padLeft = 152;
  const padRight = 56;
  const padTop = 18;
  const padBottom = 34;
  const chartWidth = width - padLeft - padRight;
  const height = padTop + rows.length * rowHeight + padBottom;
  const ticks = [0, 0.25, 0.5, 0.75, 1.0];

  return (
    <div>
      <div className="chart-legend">
        <span className="legend-item">
          <span className="legend-swatch" style={{ background: "#9bb5ae" }} />
          Pretrained DTD (Zero-shot)
        </span>
        <span className="legend-item">
          <span className="legend-swatch" style={{ background: "#11665e" }} />
          Fine-tuned DTD (VN)
        </span>
      </div>
      <svg
        className="chart-svg"
        viewBox={`0 0 ${width} ${height}`}
        role="img"
        aria-label={`Biểu đồ so sánh ${metric.toUpperCase()} giữa Pretrained và Fine-tuned DTD`}
      >
        {ticks.map((t) => {
          const x = padLeft + t * chartWidth;
          return (
            <g key={t}>
              <line x1={x} y1={padTop} x2={x} y2={height - padBottom} stroke="#e3e7e1" strokeWidth="1" />
              <text
                x={x}
                y={height - 10}
                textAnchor="middle"
                fontSize="11"
                fill="#536570"
                fontFamily="Space Grotesk, sans-serif"
              >
                {t.toFixed(2)}
              </text>
            </g>
          );
        })}

        {rows.map((row, idx) => {
          const y0 = padTop + idx * rowHeight + 8;
          const preVal = row.pretrained[metric];
          const ftVal = row.finetuned[metric];
          const preW = Math.max(2, preVal * chartWidth);
          const ftW = Math.max(2, ftVal * chartWidth);

          return (
            <g key={row.category}>
              <text
                x={padLeft - 12}
                y={y0 + 21}
                textAnchor="end"
                fontSize="12"
                fontWeight="600"
                fill="#172c35"
              >
                {row.label}
              </text>

              <rect x={padLeft} y={y0} width={preW} height={15} rx="4" fill="#9bb5ae" />
              <text
                x={padLeft + preW + 6}
                y={y0 + 12}
                fontSize="11"
                fill="#536570"
                fontFamily="Space Grotesk, sans-serif"
              >
                {preVal.toFixed(4)}
              </text>

              <rect x={padLeft} y={y0 + 19} width={ftW} height={15} rx="4" fill="#11665e" />
              <text
                x={padLeft + ftW + 6}
                y={y0 + 31}
                fontSize="11"
                fontWeight="700"
                fill="#0b4e49"
                fontFamily="Space Grotesk, sans-serif"
              >
                {ftVal.toFixed(4)}
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}

interface RobustnessLineChartProps {
  rows: ExperimentsData["vn_robustness_jpeg"]["rows"];
}

export function RobustnessLineChart({ rows }: RobustnessLineChartProps) {
  const width = 560;
  const height = 240;
  const pad = { top: 24, right: 32, bottom: 38, left: 48 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const xAt = (i: number) =>
    pad.left + (rows.length > 1 ? (i / (rows.length - 1)) * plotW : plotW / 2);
  const yAt = (val: number) => pad.top + (1 - val) * plotH;

  const f1Points = rows.map((r, i) => `${xAt(i)},${yAt(r.f1)}`).join(" ");
  const iouPoints = rows.map((r, i) => `${xAt(i)},${yAt(r.iou)}`).join(" ");

  return (
    <div>
      <div className="chart-legend">
        <span className="legend-item">
          <span className="legend-swatch" style={{ background: "#11665e" }} />
          F1-score
        </span>
        <span className="legend-item">
          <span className="legend-swatch" style={{ background: "#b45b20" }} />
          IoU
        </span>
      </div>
      <svg
        className="chart-svg"
        viewBox={`0 0 ${width} ${height}`}
        role="img"
        aria-label="Biểu đồ độ bền vững nén JPEG của Fine-tuned DTD"
      >
        {[0, 0.25, 0.5, 0.75, 1.0].map((v) => (
          <g key={v}>
            <line x1={pad.left} y1={yAt(v)} x2={width - pad.right} y2={yAt(v)} stroke="#e3e7e1" strokeWidth="1" />
            <text
              x={pad.left - 8}
              y={yAt(v) + 4}
              textAnchor="end"
              fontSize="11"
              fill="#536570"
              fontFamily="Space Grotesk, sans-serif"
            >
              {v.toFixed(2)}
            </text>
          </g>
        ))}

        <polyline fill="none" stroke="#11665e" strokeWidth="3" points={f1Points} />
        <polyline fill="none" stroke="#b45b20" strokeWidth="2.5" strokeDasharray="6 4" points={iouPoints} />

        {rows.map((r, i) => {
          const x = xAt(i);
          return (
            <g key={r.quality}>
              <circle cx={x} cy={yAt(r.f1)} r="5.5" fill="#11665e" stroke="#fffefa" strokeWidth="2" />
              <text
                x={x}
                y={yAt(r.f1) - 10}
                textAnchor="middle"
                fontSize="11"
                fontWeight="700"
                fill="#0b4e49"
                fontFamily="Space Grotesk, sans-serif"
              >
                {r.f1.toFixed(3)}
              </text>

              <circle cx={x} cy={yAt(r.iou)} r="5" fill="#b45b20" stroke="#fffefa" strokeWidth="2" />
              <text
                x={x}
                y={yAt(r.iou) + 17}
                textAnchor="middle"
                fontSize="10.5"
                fontWeight="700"
                fill="#b45b20"
                fontFamily="Space Grotesk, sans-serif"
              >
                {r.iou.toFixed(3)}
              </text>

              <text
                x={x}
                y={height - 10}
                textAnchor="middle"
                fontSize="11.5"
                fontWeight="600"
                fill="#172c35"
                fontFamily="Space Grotesk, sans-serif"
              >
                {r.quality}
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}

interface TrainingCurveChartProps {
  history: ExperimentsData["vn_training_history"];
}

export function TrainingCurveChart({ history }: TrainingCurveChartProps) {
  const width = 680;
  const height = 250;
  const pad = { top: 24, right: 28, bottom: 38, left: 48 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const maxEpoch = history[history.length - 1]?.epoch ?? 30;
  const xAt = (epoch: number) => pad.left + ((epoch - 1) / Math.max(1, maxEpoch - 1)) * plotW;
  const yAt = (val: number) => pad.top + (1 - val) * plotH;

  const f1Line = history.map((h) => `${xAt(h.epoch)},${yAt(h.val_f1)}`).join(" ");
  const iouLine = history.map((h) => `${xAt(h.epoch)},${yAt(h.val_iou)}`).join(" ");
  const lossLine = history.map((h) => `${xAt(h.epoch)},${yAt(h.train_loss)}`).join(" ");
  const bestEpoch = history.reduce((acc, cur) => (cur.val_f1 > acc.val_f1 ? cur : acc), history[0]);

  return (
    <div>
      <div className="chart-legend">
        <span className="legend-item">
          <span className="legend-swatch" style={{ background: "#11665e" }} />
          Val F1-score
        </span>
        <span className="legend-item">
          <span className="legend-swatch" style={{ background: "#5f9c92" }} />
          Val IoU
        </span>
        <span className="legend-item">
          <span className="legend-swatch" style={{ background: "#b45b20" }} />
          Train Loss (CE + Lovász)
        </span>
        <span className="legend-item">
          <span className="legend-dot" style={{ background: "#b45b20" }} />
          Best checkpoint (Epoch {bestEpoch.epoch}: F1 {bestEpoch.val_f1.toFixed(4)})
        </span>
      </div>
      <svg
        className="chart-svg"
        viewBox={`0 0 ${width} ${height}`}
        role="img"
        aria-label="Đường cong huấn luyện 30 epoch của DTD trên VN-DocTampered"
      >
        {[0, 0.25, 0.5, 0.75, 1.0].map((v) => (
          <g key={v}>
            <line x1={pad.left} y1={yAt(v)} x2={width - pad.right} y2={yAt(v)} stroke="#e3e7e1" strokeWidth="1" />
            <text
              x={pad.left - 8}
              y={yAt(v) + 4}
              textAnchor="end"
              fontSize="11"
              fill="#536570"
              fontFamily="Space Grotesk, sans-serif"
            >
              {v.toFixed(2)}
            </text>
          </g>
        ))}

        {[1, 5, 10, 15, 20, 25, 30].map((ep) => (
          <text
            key={ep}
            x={xAt(ep)}
            y={height - 10}
            textAnchor="middle"
            fontSize="11"
            fill="#536570"
            fontFamily="Space Grotesk, sans-serif"
          >
            E{ep}
          </text>
        ))}

        <polyline fill="none" stroke="#b45b20" strokeWidth="2" strokeDasharray="5 4" points={lossLine} />
        <polyline fill="none" stroke="#5f9c92" strokeWidth="2.2" points={iouLine} />
        <polyline fill="none" stroke="#11665e" strokeWidth="3" points={f1Line} />

        <line
          x1={xAt(bestEpoch.epoch)}
          y1={pad.top}
          x2={xAt(bestEpoch.epoch)}
          y2={height - pad.bottom}
          stroke="#b45b20"
          strokeOpacity="0.35"
          strokeDasharray="3 3"
        />
        <circle
          cx={xAt(bestEpoch.epoch)}
          cy={yAt(bestEpoch.val_f1)}
          r="6.5"
          fill="#b45b20"
          stroke="#fffefa"
          strokeWidth="2.5"
        />
        <text
          x={xAt(bestEpoch.epoch) - 8}
          y={yAt(bestEpoch.val_f1) - 12}
          textAnchor="end"
          fontSize="11"
          fontWeight="700"
          fill="#b45b20"
          fontFamily="Space Grotesk, sans-serif"
        >
          E{bestEpoch.epoch} · {bestEpoch.val_f1.toFixed(4)}
        </text>
      </svg>
    </div>
  );
}
