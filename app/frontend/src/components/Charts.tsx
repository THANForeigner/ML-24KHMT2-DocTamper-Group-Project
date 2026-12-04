import { useState } from "react";
import type { ExperimentsData } from "../types";

interface ComparisonBarChartProps {
  rows: ExperimentsData["vn_comparison"];
  metric: "iou" | "f1" | "recall" | "precision";
}

export function ComparisonBarChart({ rows, metric }: ComparisonBarChartProps) {
  const [hovered, setHovered] = useState<string | null>(null);
  const width = 680;
  const rowHeight = 56;
  const padLeft = 152;
  const padRight = 72;
  const padTop = 18;
  const padBottom = 34;
  const chartWidth = width - padLeft - padRight;
  const height = padTop + rows.length * rowHeight + padBottom;
  const ticks = [0, 0.25, 0.5, 0.75, 1.0];

  const activeRow = rows.find((r) => r.category === hovered);

  return (
    <div className="chart-block">
      <div className="chart-header-row">
        <div className="chart-legend" style={{ marginBottom: 0 }}>
          <span className="legend-item">
            <span className="legend-swatch" style={{ background: "#9bb5ae" }} />
            Pretrained DTD (Zero-shot)
          </span>
          <span className="legend-item">
            <span className="legend-swatch" style={{ background: "#11665e" }} />
            Fine-tuned DTD (VN)
          </span>
        </div>
        <div className="chart-readout" aria-live="polite">
          {activeRow ? (
            <>
              <strong>{activeRow.label}:</strong> Pre {activeRow.pretrained[metric].toFixed(4)} → FT{" "}
              <strong>{activeRow.finetuned[metric].toFixed(4)}</strong> (Δ{" "}
              {activeRow.finetuned[metric] - activeRow.pretrained[metric] >= 0 ? "+" : ""}
              {(activeRow.finetuned[metric] - activeRow.pretrained[metric]).toFixed(4)})
            </>
          ) : (
            <span>Di chuột lên từng nhóm để xem độ chênh lệch chi tiết</span>
          )}
        </div>
      </div>
      <div className="chart-scroll-wrap">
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
                fontSize="12"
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
          const isHot = hovered === row.category;

          return (
            <g
              key={row.category}
              onMouseEnter={() => setHovered(row.category)}
              onMouseLeave={() => setHovered(null)}
              style={{ cursor: "pointer" }}
            >
              {isHot && (
                <rect
                  x={4}
                  y={y0 - 6}
                  width={width - 8}
                  height={46}
                  rx="8"
                  fill="#eef4f1"
                />
              )}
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

              <rect className="chart-bar" x={padLeft} y={y0} width={preW} height={15} rx="4" fill="#9bb5ae" />
              <text
                x={padLeft + preW + 6}
                y={y0 + 12}
                fontSize="12"
                fill="#536570"
                fontFamily="Space Grotesk, sans-serif"
              >
                {preVal.toFixed(4)}
              </text>

              <rect
                className="chart-bar"
                x={padLeft}
                y={y0 + 19}
                width={ftW}
                height={15}
                rx="4"
                fill={isHot ? "#0b4e49" : "#11665e"}
              />
              <text
                x={padLeft + ftW + 6}
                y={y0 + 31}
                fontSize="12"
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
      <span className="scroll-cue" aria-hidden="true">Vuốt ngang để xem đầy đủ biểu đồ →</span>
    </div>
  );
}

interface RobustnessLineChartProps {
  rows: ExperimentsData["vn_robustness_jpeg"]["rows"];
}

export function RobustnessLineChart({ rows }: RobustnessLineChartProps) {
  const [hoveredIdx, setHoveredIdx] = useState<number | null>(null);
  const width = 460;
  const height = 240;
  const pad = { top: 28, right: 24, bottom: 38, left: 52 };
  const insetLeft = 36;
  const insetRight = 24;
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;
  const innerW = plotW - insetLeft - insetRight;

  const xAt = (i: number) =>
    pad.left + insetLeft + (rows.length > 1 ? (i / (rows.length - 1)) * innerW : innerW / 2);
  const yAt = (val: number) => pad.top + (1 - val) * plotH;

  const f1Points = rows.map((r, i) => `${xAt(i)},${yAt(r.f1)}`).join(" ");
  const iouPoints = rows.map((r, i) => `${xAt(i)},${yAt(r.iou)}`).join(" ");
  const active = hoveredIdx !== null ? rows[hoveredIdx] : null;

  return (
    <div className="chart-block">
      <div className="chart-header-row">
        <div className="chart-legend" style={{ marginBottom: 0 }}>
          <span className="legend-item">
            <span className="legend-swatch" style={{ background: "#11665e" }} />
            F1-score
          </span>
          <span className="legend-item">
            <span className="legend-swatch" style={{ background: "#b45b20" }} />
            IoU
          </span>
        </div>
        <div className="chart-readout" aria-live="polite">
          {active ? (
            <>
              <strong>{active.quality}:</strong> F1 {active.f1.toFixed(4)} · IoU{" "}
              {active.iou.toFixed(4)} · P {active.precision.toFixed(4)} · R{" "}
              {active.recall.toFixed(4)}
            </>
          ) : (
            <span>Di chuột lên từng mốc nén</span>
          )}
        </div>
      </div>
      <div className="chart-scroll-wrap chart-scroll-compact">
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
              fontSize="13"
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
          const isHot = hoveredIdx === i;
          return (
            <g
              key={r.quality}
              onMouseEnter={() => setHoveredIdx(i)}
              onMouseLeave={() => setHoveredIdx(null)}
              style={{ cursor: "pointer" }}
            >
              <rect x={x - 36} y={pad.top} width={72} height={plotH} fill="transparent" />
              {isHot && (
                <line
                  x1={x}
                  y1={pad.top}
                  x2={x}
                  y2={height - pad.bottom}
                  stroke="#11665e"
                  strokeOpacity="0.25"
                  strokeWidth="2"
                />
              )}
              <circle
                cx={x}
                cy={yAt(r.f1)}
                r={isHot ? 7 : 5.5}
                fill="#11665e"
                stroke="#fffefa"
                strokeWidth="2"
              />
              <text
                x={x}
                y={yAt(r.f1) - 10}
                textAnchor="middle"
                fontSize="13"
                fontWeight="700"
                fill="#0b4e49"
                fontFamily="Space Grotesk, sans-serif"
              >
                {r.f1.toFixed(3)}
              </text>

              <circle
                cx={x}
                cy={yAt(r.iou)}
                r={isHot ? 6.5 : 5}
                fill="#b45b20"
                stroke="#fffefa"
                strokeWidth="2"
              />
              <text
                x={x}
                y={yAt(r.iou) + 18}
                textAnchor="middle"
                fontSize="13"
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
                fontSize="13"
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
      <span className="scroll-cue" aria-hidden="true">Vuốt ngang để xem đầy đủ biểu đồ →</span>
    </div>
  );
}

interface TrainingCurveChartProps {
  history: ExperimentsData["vn_training_history"];
}

export function TrainingCurveChart({ history }: TrainingCurveChartProps) {
  const [hoveredEpoch, setHoveredEpoch] = useState<number | null>(null);
  const width = 680;
  const height = 256;
  const pad = { top: 28, right: 28, bottom: 40, left: 54 };
  const insetX = 18;
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;
  const innerW = plotW - insetX * 2;

  const maxEpoch = history[history.length - 1]?.epoch ?? 30;
  const xAt = (epoch: number) => pad.left + insetX + ((epoch - 1) / Math.max(1, maxEpoch - 1)) * innerW;
  const yAt = (val: number) => pad.top + (1 - val) * plotH;

  const f1Line = history.map((h) => `${xAt(h.epoch)},${yAt(h.val_f1)}`).join(" ");
  const iouLine = history.map((h) => `${xAt(h.epoch)},${yAt(h.val_iou)}`).join(" ");
  const lossLine = history.map((h) => `${xAt(h.epoch)},${yAt(h.train_loss)}`).join(" ");
  const bestEpoch = history.reduce((acc, cur) => (cur.val_f1 > acc.val_f1 ? cur : acc), history[0]);
  const active = history.find((h) => h.epoch === hoveredEpoch) ?? bestEpoch;

  return (
    <div className="chart-block">
      <div className="chart-header-row">
        <div className="chart-legend" style={{ marginBottom: 0 }}>
          <span className="legend-item">
            <span className="legend-swatch" style={{ background: "#11665e" }} />
            Val F1
          </span>
          <span className="legend-item">
            <span className="legend-swatch" style={{ background: "#5f9c92" }} />
            Val IoU
          </span>
          <span className="legend-item">
            <span className="legend-swatch" style={{ background: "#b45b20" }} />
            Train Loss
          </span>
        </div>
        <div className="chart-readout" aria-live="polite">
          <strong>Epoch {active.epoch}:</strong> Val F1{" "}
          <strong>{active.val_f1.toFixed(4)}</strong> · Val IoU {active.val_iou.toFixed(4)} · Loss{" "}
          {active.train_loss.toFixed(4)}
          {active.saved_best ? " · Lưu Best" : ""}
        </div>
      </div>
      <div className="chart-scroll-wrap">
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
              fontSize="13"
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
            fontSize="12"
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
          x1={xAt(active.epoch)}
          y1={pad.top}
          x2={xAt(active.epoch)}
          y2={height - pad.bottom}
          stroke="#b45b20"
          strokeOpacity="0.35"
          strokeDasharray="3 3"
        />

        {history.map((h) => {
          const x = xAt(h.epoch);
          return (
            <rect
              key={h.epoch}
              x={x - plotW / 60}
              y={pad.top}
              width={plotW / 30}
              height={plotH}
              fill="transparent"
              style={{ cursor: "pointer" }}
              onMouseEnter={() => setHoveredEpoch(h.epoch)}
              onMouseLeave={() => setHoveredEpoch(null)}
            />
          );
        })}

        <circle
          cx={xAt(active.epoch)}
          cy={yAt(active.val_f1)}
          r="6"
          fill="#b45b20"
          stroke="#fffefa"
          strokeWidth="2.5"
        />
        <text
          x={active.epoch > 22 ? xAt(active.epoch) - 10 : xAt(active.epoch) + 10}
          y={yAt(active.val_f1) - 10}
          textAnchor={active.epoch > 22 ? "end" : "start"}
          fontSize="12"
          fontWeight="700"
          fill="#b45b20"
          fontFamily="Space Grotesk, sans-serif"
        >
          E{active.epoch} · {active.val_f1.toFixed(4)}
        </text>
      </svg>
      </div>
      <span className="scroll-cue" aria-hidden="true">Vuốt ngang để xem đầy đủ biểu đồ →</span>
    </div>
  );
}
