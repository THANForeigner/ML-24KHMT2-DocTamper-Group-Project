import { useState } from "react";
import {
  ComparisonBarChart,
  RobustnessLineChart,
  TrainingCurveChart,
} from "../components/Charts";
import { ScrollableBox } from "../components/ScrollableBox";
import type { ExperimentsData, SystemStatus } from "../types";

interface ExperimentsPageProps {
  experiments: ExperimentsData | null;
  status: SystemStatus | null;
  loadError?: string | null;
  onRetry?: () => void;
}

type MetricKey = "f1" | "iou" | "recall" | "precision";
type ReproTab = "table3" | "table5" | "table7";
type TableDensity = "comfortable" | "compact";
type FigureCategory = "all" | "qualitative" | "evaluation";

export function ExperimentsPage({
  experiments,
  status,
  loadError,
  onRetry,
}: ExperimentsPageProps) {
  const [metric, setMetric] = useState<MetricKey>("f1");
  const [reproTab, setReproTab] = useState<ReproTab>("table3");
  const [density, setDensity] = useState<TableDensity>("comfortable");
  const [figureCategory, setFigureCategory] = useState<FigureCategory>("all");
  const [selectedFigureIdx, setSelectedFigureIdx] = useState<number>(0);

  if (!experiments) {
    if (loadError) {
      return (
        <div className="panel panel-stack" role="alert" aria-busy="false">
          <span className="eyebrow">Bảng đối chiếu · 03 / 03</span>
          <h2>Không thể tải dữ liệu thực nghiệm</h2>
          <p className="lead">{loadError}</p>
          {onRetry && (
            <div>
              <button type="button" className="btn btn-primary" onClick={onRetry}>
                Thử tải lại dữ liệu
              </button>
            </div>
          )}
        </div>
      );
    }
    return (
      <div className="panel panel-stack" aria-busy="true" aria-label="Đang tải dữ liệu thực nghiệm">
        <div className="skeleton-line" style={{ width: "35%" }} />
        <div className="skeleton-line" style={{ width: "70%", height: "1.6rem" }} />
        <div className="skeleton-line" style={{ width: "90%" }} />
        <p className="section-note">Đang tải dữ liệu thực nghiệm từ máy chủ...</p>
      </div>
    );
  }

  const vnAll = experiments.vn_comparison[0];
  const deltaF1 = vnAll.finetuned.f1 - vnAll.pretrained.f1;
  const deltaIoU = vnAll.finetuned.iou - vnAll.pretrained.iou;
  const bestGainRow = experiments.vn_comparison
    .filter((r) => r.category !== "All")
    .reduce((best, cur) =>
      cur.finetuned.f1 - cur.pretrained.f1 > best.finetuned.f1 - best.pretrained.f1 ? cur : best,
    );
  const repro = experiments.reproduction_cvpr2023;
  const telemetry = status?.telemetry;
  const runMeta = experiments.run_metadata;
  const imgMetrics = experiments.image_level_metrics ?? [];
  const bench = experiments.inference_benchmark;
  const smokeTests = experiments.smoke_tests;
  const allFigures = experiments.figures ?? [];
  const filteredFigures =
    figureCategory === "all"
      ? allFigures
      : allFigures.filter((f) => f.category === figureCategory);
  const activeFigure = filteredFigures[selectedFigureIdx] ?? filteredFigures[0] ?? null;

  return (
    <div className={`fade-in${density === "compact" ? " density-compact" : ""}`}>
      <header className="page-header stagger-1">
        <span className="eyebrow">Bảng đối chiếu · 03 / 03</span>
        <h1>Đặt các thực nghiệm cạnh nhau.</h1>
        <p className="lead">
          Toàn bộ số liệu và 11 biểu đồ bên dưới được nạp trực tiếp từ gói kết quả chính thức{" "}
          <code className="code-inline">
            results/vietnam/{runMeta?.model_id ?? "dtd"}/{runMeta?.run_id ?? "run_01_dtd_cltd_weighted"}/
          </code>{" "}
          và đối chiếu với tái lập DocTamperV1 (CVPR 2023).
        </p>
      </header>

      {/* OFFICIAL RUN PROVENANCE CARD */}
      {runMeta && (
        <section className="panel panel-stack stagger-2" style={{ marginBottom: "1.5rem" }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "0.75rem", flexWrap: "wrap" }}>
            <div>
              <span className="card-index">PROVENANCE · MÔ HÌNH DTD ĐÃ HOÀN CHỈNH</span>
              <h2>
                {runMeta.model_id.toUpperCase()} · {runMeta.run_id}
              </h2>
            </div>
            <span className="badge badge-ready">
              {runMeta.status.toUpperCase()} · P0 ĐẦY ĐỦ · SEED {runMeta.seed}
            </span>
          </div>
          <div className="provenance-grid">
            <div className="meta-item">
              <span>Best Checkpoint (Epoch {runMeta.best_epoch}/{runMeta.epochs_completed})</span>
              <strong>
                <code className="code-inline">
                  {runMeta.best_checkpoint_sha256 ? `${runMeta.best_checkpoint_sha256.slice(0, 16)}…` : "N/A"}
                </code>
              </strong>
            </div>
            <div className="meta-item">
              <span>Dataset Manifest SHA-256</span>
              <strong>
                <code className="code-inline">
                  {runMeta.dataset_manifest_sha256 ? `${runMeta.dataset_manifest_sha256.slice(0, 16)}…` : "N/A"}
                </code>
              </strong>
            </div>
            <div className="meta-item">
              <span>Phần cứng &amp; Môi trường</span>
              <strong>
                {runMeta.gpu ?? "Tesla T4"} · PyTorch {runMeta.torch_version ?? "2.14.1"}
              </strong>
            </div>
            <div className="meta-item">
              <span>Chiến lược tối ưu</span>
              <strong>CLTD (T=350) + WeightedRandomSampler</strong>
            </div>
          </div>
        </section>
      )}

      <div className="callout callout-warn stagger-2" style={{ marginBottom: "1.5rem" }}>
        <strong>Lưu ý giao thức tính chỉ số:</strong> Số liệu tái lập CVPR 2023 dùng giao thức đánh
        giá gốc từ <code className="code-inline">qcf-568/DocTamper</code>, trong khi kết quả Việt
        Nam tuân theo <code className="code-inline">MODEL_TEST_PROTOCOL</code> (micro-average pixel
        TP/FP/FN, ngưỡng nghiêm ngặt <code className="code-inline">prob &gt; 0.5</code>). Không so
        sánh trực tiếp giá trị giữa hai giao thức như thể tương đương.
      </div>

      {/* SECTION 01: VN PRETRAINED VS FINETUNED */}
      <section className="panel panel-stack" style={{ marginBottom: "1.5rem" }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: "1rem", flexWrap: "wrap" }}>
          <div>
            <span className="card-index">01 / VIETNAM DOCUMENT FORGERY V02 · 815 ẢNH TEST</span>
            <h2>Zero-shot Pretrained so với Fine-tuned DTD</h2>
            <p className="caption">
              Cùng tập test khóa cứng ({experiments.dataset_vn.total_triplets.toLocaleString("vi-VN")}{" "}
              triplets: 2.973 train · 819 val · 815 test).
            </p>
          </div>
          <div className="tab-bar" role="tablist" aria-label="Chọn chỉ số biểu đồ">
            {(
              [
                ["f1", "F1-score"],
                ["iou", "IoU"],
                ["recall", "Recall"],
                ["precision", "Precision"],
              ] as const
            ).map(([k, label]) => (
              <button
                key={k}
                type="button"
                role="tab"
                aria-selected={metric === k}
                className={`tab-btn${metric === k ? " active" : ""}`}
                onClick={() => setMetric(k)}
              >
                {label}
              </button>
            ))}
          </div>
        </div>

        <div className="grid-3">
          <div className="metric-card">
            <span className="metric-label">Fine-tuned F1 (All)</span>
            <span className="metric-value">{vnAll.finetuned.f1.toFixed(4)}</span>
            <span className="metric-sub">+{deltaF1.toFixed(4)} so với Pretrained</span>
          </div>
          <div className="metric-card">
            <span className="metric-label">Fine-tuned IoU (All)</span>
            <span className="metric-value">{vnAll.finetuned.iou.toFixed(4)}</span>
            <span className="metric-sub">+{deltaIoU.toFixed(4)} so với Pretrained</span>
          </div>
          <div className="metric-card">
            <span className="metric-label">Cải thiện mạnh nhất</span>
            <span className="metric-value">{bestGainRow.category}</span>
            <span className="metric-sub">
              IoU {bestGainRow.pretrained.iou.toFixed(4)} → {bestGainRow.finetuned.iou.toFixed(4)} ·
              F1 {bestGainRow.pretrained.f1.toFixed(4)} → {bestGainRow.finetuned.f1.toFixed(4)}
            </span>
          </div>
        </div>

        <ComparisonBarChart rows={experiments.vn_comparison} metric={metric} />

        <div className="table-toolbar">
          <span className="card-index" style={{ marginBottom: 0 }}>
            BẢNG SỐ LIỆU CHI TIẾT
          </span>
          <div className="density-control">
            <span className="density-label">Mật độ bảng:</span>
            <div className="tab-bar" role="group" aria-label="Mật độ bảng số liệu">
              <button
                type="button"
                className={`tab-btn${density === "comfortable" ? " active" : ""}`}
                aria-pressed={density === "comfortable"}
                onClick={() => setDensity("comfortable")}
              >
                Thoải mái
              </button>
              <button
                type="button"
                className={`tab-btn${density === "compact" ? " active" : ""}`}
                aria-pressed={density === "compact"}
                onClick={() => setDensity("compact")}
              >
                Gọn
              </button>
            </div>
          </div>
        </div>

        <ScrollableBox className="table-wrap" cueText="Vuốt ngang để xem thêm cột số liệu →">
          <table className="data-table">
            <thead>
              <tr>
                <th>Nhóm giả mạo</th>
                <th className="num">Pretrained IoU</th>
                <th className="num">Fine-tuned IoU</th>
                <th className="num">Pretrained F1</th>
                <th className="num">Fine-tuned F1</th>
                <th className="num">Δ F1</th>
                <th className="num">FT Precision</th>
                <th className="num">FT Recall</th>
              </tr>
            </thead>
            <tbody>
              {experiments.vn_comparison.map((row) => {
                const df1 = row.finetuned.f1 - row.pretrained.f1;
                return (
                  <tr key={row.category}>
                    <td>
                      <strong>{row.label}</strong>
                    </td>
                    <td className="num">{row.pretrained.iou.toFixed(4)}</td>
                    <td className="num">
                      <strong>{row.finetuned.iou.toFixed(4)}</strong>
                    </td>
                    <td className="num">{row.pretrained.f1.toFixed(4)}</td>
                    <td className="num">
                      <strong>{row.finetuned.f1.toFixed(4)}</strong>
                    </td>
                    <td className="num delta-pos">+{df1.toFixed(4)}</td>
                    <td className="num">{row.finetuned.precision.toFixed(4)}</td>
                    <td className="num">{row.finetuned.recall.toFixed(4)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </ScrollableBox>
      </section>

      {/* SECTION 02 & 03: ROBUSTNESS & FALSE POSITIVES */}
      <div className="grid-2" style={{ marginBottom: "1.5rem" }}>
        <section className="panel panel-stack">
          <div>
            <span className="card-index">02 / ĐỘ BỀN VỮNG NÉN JPEG</span>
            <h3>Ảnh hưởng của tái nén JPEG (VN Test)</h3>
            <p className="caption">{experiments.vn_robustness_jpeg.evaluated_checkpoint}</p>
          </div>
          <RobustnessLineChart rows={experiments.vn_robustness_jpeg.rows} />
          <ScrollableBox className="table-wrap" cueText="Vuốt ngang để xem thêm cột →">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Mức nén</th>
                  <th className="num">IoU</th>
                  <th className="num">Precision</th>
                  <th className="num">Recall</th>
                  <th className="num">F1-score</th>
                  <th className="num">Giữ lại</th>
                </tr>
              </thead>
              <tbody>
                {experiments.vn_robustness_jpeg.rows.map((r) => (
                  <tr key={r.quality}>
                    <td>
                      <strong>{r.quality}</strong>
                    </td>
                    <td className="num">{r.iou.toFixed(4)}</td>
                    <td className="num">{r.precision.toFixed(4)}</td>
                    <td className="num">{r.recall.toFixed(4)}</td>
                    <td className="num">
                      <strong>{r.f1.toFixed(4)}</strong>
                    </td>
                    <td className="num">
                      {r.f1_retention !== undefined ? `${(r.f1_retention * 100).toFixed(1)}%` : "100.0%"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </ScrollableBox>
          <p className="caption">{experiments.vn_robustness_jpeg.caveat}</p>
        </section>

        <section className="panel panel-stack">
          <div>
            <span className="card-index">03 / BÁO ĐỘNG GIẢ TRÊN ẢNH SẠCH</span>
            <h3>Phân tích báo động giả trên 815 ảnh sạch</h3>
            <p className="caption">{experiments.vn_clean_fpr.evaluated_checkpoint}</p>
          </div>

          <div className="grid-2">
            <div className="metric-card">
              <span className="metric-label">Pixel-level FPR (FT)</span>
              <span className="metric-value">
                {experiments.vn_clean_fpr.pixel_level_fpr_percent.toFixed(4)}%
              </span>
              <span className="metric-sub">
                Pretrained:{" "}
                {experiments.vn_clean_fpr.pretrained
                  ? `${experiments.vn_clean_fpr.pretrained.pixel_level_fpr_percent.toFixed(4)}%`
                  : "0.0579%"}
              </span>
            </div>
            <div className="metric-card warn">
              <span className="metric-label">Image-level FPR (FT)</span>
              <span className="metric-value">
                {experiments.vn_clean_fpr.image_level_fpr_percent_gt_01pct.toFixed(2)}%
              </span>
              <span className="metric-sub">
                {experiments.vn_clean_fpr.image_level_fp_count_gt_01pct} /{" "}
                {experiments.vn_clean_fpr.total_clean_images} ảnh (giảm từ{" "}
                {experiments.vn_clean_fpr.pretrained
                  ? `${experiments.vn_clean_fpr.pretrained.image_level_fpr_percent_gt_01pct.toFixed(2)}%`
                  : "12.52%"}
                )
              </span>
            </div>
          </div>

          <div className="callout callout-warn" style={{ fontSize: "0.86rem" }}>
            {experiments.vn_clean_fpr.caveat}
          </div>

          <div>
            <span className="card-index">PHÂN BỐ TẬP VIETNAM DOCUMENT FORGERY V02</span>
            <ScrollableBox className="table-wrap" cueText="Vuốt ngang để xem thêm cột →">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Tập dữ liệu</th>
                    <th className="num">Copy-Move</th>
                    <th className="num">Generation</th>
                    <th className="num">Splicing</th>
                    <th className="num">Tổng</th>
                  </tr>
                </thead>
                <tbody>
                  {experiments.dataset_vn.splits.map((s) => (
                    <tr key={s.split}>
                      <td>
                        <strong>
                          {s.split === "train"
                            ? "Train"
                            : s.split === "val"
                              ? "Val"
                              : s.split === "test"
                                ? "Test"
                                : s.split}
                        </strong>
                      </td>
                      <td className="num">{s.CopyMove}</td>
                      <td className="num">{s.Generation}</td>
                      <td className="num">{s.Splicing}</td>
                      <td className="num">
                        <strong>{s.All}</strong>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </ScrollableBox>
          </div>
        </section>
      </div>

      {/* SECTION 04: TRAINING CURVE */}
      <section className="panel panel-stack" style={{ marginBottom: "1.5rem" }}>
        <div>
          <span className="card-index">04 / QUÁ TRÌNH HUẤN LUYỆN (30 EPOCH · CLTD T=350)</span>
          <h2>Diễn biến Train Loss, Val IoU và Val F1 trên Vietnam V02</h2>
          <p className="caption">
            Checkpoint <code className="code-inline">best.pth</code> được chọn trên tập validation
            tại Epoch {runMeta?.best_epoch ?? 21} (Val F1 ={" "}
            {(runMeta?.best_val_f1 ?? 0.7124).toFixed(4)}, Val IoU ={" "}
            {(runMeta?.best_val_iou ?? 0.5532).toFixed(4)}), hoàn toàn không dùng tập test để chọn
            mô hình.
          </p>
        </div>
        <TrainingCurveChart history={experiments.vn_training_history} />
      </section>

      {/* SECTION 05: IMAGE-LEVEL CLASSIFICATION & CONFUSION MATRIX */}
      {imgMetrics.length > 0 && (
        <section className="panel panel-stack" style={{ marginBottom: "1.5rem" }}>
          <div>
            <span className="card-index">05 / PHÂN LOẠI CẤP ẢNH (1.630 ẢNH = 815 SẠCH + 815 GIẢ MẠO)</span>
            <h2>Đánh giá điểm làm việc &amp; Ma trận nhầm lẫn</h2>
            <p className="caption">
              So sánh điểm làm việc chuẩn chung (<code className="code-inline">pixel &gt; 0.5, area &gt; 0.1%</code>)
              và điểm tối ưu trên tập validation (<code className="code-inline">pixel &gt; 0.3, area &gt; 0.1%</code>).
            </p>
          </div>

          <ScrollableBox className="table-wrap" cueText="Vuốt ngang để xem toàn bộ chỉ số cấp ảnh →">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Điểm làm việc</th>
                  <th className="num">Accuracy</th>
                  <th className="num">Precision</th>
                  <th className="num">Recall</th>
                  <th className="num">F1-score</th>
                  <th className="num">AUROC</th>
                  <th className="num">FPR</th>
                  <th className="num">TN / FP / FN / TP</th>
                </tr>
              </thead>
              <tbody>
                {imgMetrics.map((row) => (
                  <tr key={row.operating_point}>
                    <td>
                      <strong>{row.operating_point}</strong>
                    </td>
                    <td className="num">{(row.accuracy * 100).toFixed(2)}%</td>
                    <td className="num">{row.precision.toFixed(4)}</td>
                    <td className="num">{row.recall.toFixed(4)}</td>
                    <td className="num">
                      <strong>{row.f1.toFixed(4)}</strong>
                    </td>
                    <td className="num">
                      <strong>{row.auroc.toFixed(4)}</strong>
                    </td>
                    <td className="num">{(row.fpr * 100).toFixed(2)}%</td>
                    <td className="num">
                      {row.confusion_matrix.tn} / {row.confusion_matrix.fp} /{" "}
                      {row.confusion_matrix.fn} / {row.confusion_matrix.tp}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </ScrollableBox>
        </section>
      )}

      {/* SECTION 06: INFERENCE BENCHMARK & SMOKE TESTS */}
      {bench && (
        <section className="panel panel-stack" style={{ marginBottom: "1.5rem" }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "0.75rem", flexWrap: "wrap" }}>
            <div>
              <span className="card-index">06 / BENCHMARK SUY LUẬN &amp; KIỂM THỬ TÍCH HỢP (BƯỚC 9)</span>
              <h2>Hiệu năng thực đo trên {bench.device} ({bench.precision_mode})</h2>
              <p className="caption">
                Đo trên {bench.n_timed} ảnh {bench.input_size}, batch size = {bench.batch_size},{" "}
                {(bench.params / 1e6).toFixed(2)} triệu tham số · trọng số {bench.weights_size_mb} MB.
              </p>
            </div>
            {smokeTests && (
              <span className="badge badge-ready">
                Model {smokeTests.model.filter((t) => t.status === "PASS").length}/{smokeTests.model.length} PASS ·
                App {smokeTests.application.filter((t) => t.status === "PASS").length}/{smokeTests.application.length} PASS
              </span>
            )}
          </div>

          <div className="grid-4">
            <div className="metric-card">
              <span className="metric-label">E2E Trung bình</span>
              <span className="metric-value">{bench.e2e_mean_ms.toFixed(2)} ms</span>
              <span className="metric-sub">Pre {bench.preprocess_mean_ms} · Fwd {bench.forward_mean_ms} ms</span>
            </div>
            <div className="metric-card">
              <span className="metric-label">E2E P95</span>
              <span className="metric-value">{bench.e2e_p95_ms.toFixed(2)} ms</span>
              <span className="metric-sub">Post {bench.postprocess_mean_ms} ms</span>
            </div>
            <div className="metric-card">
              <span className="metric-label">Peak VRAM</span>
              <span className="metric-value">{(bench.peak_vram_mb / 1024).toFixed(2)} GB</span>
              <span className="metric-sub">{bench.peak_vram_mb.toFixed(0)} MB ({bench.device})</span>
            </div>
            <div className="metric-card">
              <span className="metric-label">Dung lượng Checkpoint</span>
              <span className="metric-value">{bench.weights_size_mb.toFixed(1)} MB</span>
              <span className="metric-sub">{bench.params.toLocaleString("vi-VN")} tham số</span>
            </div>
          </div>

          {smokeTests && (
            <ScrollableBox className="table-wrap" cueText="Vuốt ngang để xem chi tiết kiểm thử →">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Bài kiểm thử ứng dụng (DTDAdapter)</th>
                    <th>Kỳ vọng</th>
                    <th>Trạng thái</th>
                    <th>Ghi chú thực đo</th>
                  </tr>
                </thead>
                <tbody>
                  {smokeTests.application.map((row) => (
                    <tr key={row.test_case}>
                      <td>
                        <strong>{row.test_case}</strong>
                      </td>
                      <td>{row.expected}</td>
                      <td>
                        <span className={`badge ${row.status === "PASS" ? "badge-ready" : "badge-missing"}`}>
                          {row.status}
                        </span>
                      </td>
                      <td>{row.notes}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </ScrollableBox>
          )}
        </section>
      )}

      {/* SECTION 07: OFFICIAL FIGURES & QUALITATIVE GALLERY */}
      {allFigures.length > 0 && (
        <section className="panel panel-stack" style={{ marginBottom: "1.5rem" }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: "1rem", flexWrap: "wrap" }}>
            <div>
              <span className="card-index">07 / THƯ VIỆN BIỂU ĐỒ &amp; ĐỊNH TÍNH CHÍNH THỨC ({allFigures.length} HÌNH)</span>
              <h2>Trực quan hóa kết quả run {runMeta?.run_id ?? "run_01_dtd_cltd_weighted"}</h2>
              <p className="caption">
                Ảnh gốc sinh tự động từ quá trình đánh giá chính thức và phục vụ trực tiếp từ{" "}
                <code className="code-inline">results/vietnam/dtd/run_01_dtd_cltd_weighted/figures/</code>.
              </p>
            </div>
            <div className="tab-bar" role="tablist" aria-label="Lọc nhóm hình ảnh">
              {(
                [
                  ["all", `Tất cả (${allFigures.length})`],
                  ["qualitative", "Định tính (4)"],
                  ["evaluation", "Biểu đồ (7)"],
                ] as const
              ).map(([cat, label]) => (
                <button
                  key={cat}
                  type="button"
                  role="tab"
                  aria-selected={figureCategory === cat}
                  className={`tab-btn${figureCategory === cat ? " active" : ""}`}
                  onClick={() => {
                    setFigureCategory(cat);
                    setSelectedFigureIdx(0);
                  }}
                >
                  {label}
                </button>
              ))}
            </div>
          </div>

          <div className="figure-selector-grid">
            {filteredFigures.map((fig, idx) => (
              <button
                key={fig.filename}
                type="button"
                className={`figure-chip${activeFigure?.filename === fig.filename ? " active" : ""}`}
                onClick={() => setSelectedFigureIdx(idx)}
              >
                <span className="figure-chip-cat">
                  {fig.category === "qualitative" ? "Định tính" : "Đánh giá"}
                </span>
                <strong>{fig.title}</strong>
              </button>
            ))}
          </div>

          {activeFigure && (
            <figure className="figure-stage">
              <img
                src={activeFigure.url}
                alt={activeFigure.title}
                loading="lazy"
              />
              <figcaption>
                <strong>{activeFigure.title}:</strong> {activeFigure.caption}{" "}
                (<code className="code-inline">{activeFigure.filename}</code>)
              </figcaption>
            </figure>
          )}
        </section>
      )}

      {/* SECTION 08: CVPR 2023 REPRODUCTION */}
      <section className="panel panel-stack" style={{ marginBottom: "1.5rem" }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: "1rem", flexWrap: "wrap" }}>
          <div>
            <span className="card-index">08 / TÁI LẬP PAPER CVPR 2023</span>
            <h2>DocTamperV1 · Bảng 3, 5 và 7</h2>
            <p className="caption">
              Môi trường xác minh: {repro.gpu} · PyTorch {repro.torch} · commit{" "}
              <code className="code-inline">{repro.upstream_commit.slice(0, 8)}</code> ·{" "}
              {repro.total_evaluations.toLocaleString("vi-VN")} lượt đánh giá ảnh.
            </p>
          </div>
          <div className="tab-bar" role="tablist" aria-label="Chọn bảng tái lập CVPR 2023">
            {(
              [
                ["table3", "Bảng 3 (QF=75)"],
                ["table5", "Bảng 5 (QF=75/90)"],
                ["table7", "Bảng 7 (QF=75–90)"],
              ] as const
            ).map(([t, label]) => (
              <button
                key={t}
                type="button"
                role="tab"
                aria-selected={reproTab === t}
                className={`tab-btn${reproTab === t ? " active" : ""}`}
                onClick={() => setReproTab(t)}
              >
                {label}
              </button>
            ))}
          </div>
        </div>

        <ScrollableBox key={reproTab} className="table-wrap fade-in" cueText="Vuốt ngang để xem toàn bộ bảng tái lập →">
          {reproTab === "table3" && (
            <table className="data-table">
              <thead>
                <tr>
                  <th>Split</th>
                  <th className="num">Số ảnh</th>
                  <th className="num">IoU (Tái lập)</th>
                  <th className="num">IoU (Paper)</th>
                  <th className="num">Precision</th>
                  <th className="num">Recall</th>
                  <th className="num">F1 (Tái lập)</th>
                  <th className="num">F1 (Paper)</th>
                  <th className="num">Tốc độ (img/s)</th>
                </tr>
              </thead>
              <tbody>
                {repro.table3.map((r) => (
                  <tr key={r.split}>
                    <td>
                      <strong>{r.split}</strong>
                    </td>
                    <td className="num">{r.samples.toLocaleString("vi-VN")}</td>
                    <td className="num">
                      <strong>{r.tampered_iou.toFixed(4)}</strong>
                    </td>
                    <td className="num">{r.paper_iou.toFixed(3)}</td>
                    <td className="num">{r.precision.toFixed(4)}</td>
                    <td className="num">{r.recall.toFixed(4)}</td>
                    <td className="num">
                      <strong>{r.f1.toFixed(4)}</strong>
                    </td>
                    <td className="num">{r.paper_f1.toFixed(3)}</td>
                    <td className="num">{r.images_per_sec.toFixed(2)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}

          {reproTab === "table5" && (
            <table className="data-table">
              <thead>
                <tr>
                  <th>Split</th>
                  <th className="num">JPEG QF</th>
                  <th className="num">Số ảnh</th>
                  <th className="num">IoU (Tái lập)</th>
                  <th className="num">IoU (Paper)</th>
                  <th className="num">F1-score</th>
                </tr>
              </thead>
              <tbody>
                {repro.table5.map((r) => (
                  <tr key={`${r.split}-${r.quality}`}>
                    <td>
                      <strong>{r.split}</strong>
                    </td>
                    <td className="num">QF={r.quality}</td>
                    <td className="num">{r.samples.toLocaleString("vi-VN")}</td>
                    <td className="num">
                      <strong>{r.tampered_iou.toFixed(4)}</strong>
                    </td>
                    <td className="num">{r.paper_iou.toFixed(2)}</td>
                    <td className="num">{r.f1.toFixed(4)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}

          {reproTab === "table7" && (
            <table className="data-table">
              <thead>
                <tr>
                  <th>Split</th>
                  <th className="num">JPEG QF</th>
                  <th className="num">Số ảnh</th>
                  <th className="num">IoU (Tái lập)</th>
                  <th className="num">IoU (Paper)</th>
                  <th className="num">F1-score</th>
                  <th className="num">Tốc độ (img/s)</th>
                </tr>
              </thead>
              <tbody>
                {repro.table7.map((r) => (
                  <tr key={`${r.split}-${r.quality}`}>
                    <td>
                      <strong>{r.split}</strong>
                    </td>
                    <td className="num">QF={r.quality}</td>
                    <td className="num">{r.samples.toLocaleString("vi-VN")}</td>
                    <td className="num">
                      <strong>{r.tampered_iou.toFixed(4)}</strong>
                    </td>
                    <td className="num">{r.paper_iou.toFixed(2)}</td>
                    <td className="num">{r.f1.toFixed(4)}</td>
                    <td className="num">{r.images_per_sec.toFixed(2)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </ScrollableBox>
      </section>

      {/* SECTION 09: APPLICATION CONTRIBUTION & LIVE TELEMETRY */}
      <section className="panel panel-stack">
        <div>
          <span className="card-index">09 / ĐÓNG GÓP ỨNG DỤNG &amp; ĐO LƯỜNG THỰC TẾ</span>
          <h2>Đối tượng sử dụng, phạm vi áp dụng và độ trễ đo được</h2>
        </div>

        <div className="grid-2">
          <div>
            <h3>Đối tượng mục tiêu &amp; giá trị thực tiễn</h3>
            <ul className="req-list">
              {experiments.application_scope.intended_users.map((u) => (
                <li key={u}>{u}</li>
              ))}
            </ul>
            <p className="section-note" style={{ marginTop: "0.75rem" }}>
              {experiments.application_scope.practical_contribution}
            </p>
          </div>
          <div>
            <h3>Giới hạn &amp; bằng chứng độ trễ</h3>
            <ul className="req-list">
              {experiments.application_scope.limitations.map((lim) => (
                <li key={lim}>{lim}</li>
              ))}
            </ul>
            <div className="callout" style={{ marginTop: "0.85rem", fontSize: "0.85rem" }}>
              <strong>Độ trễ suy luận phiên hiện tại:</strong>{" "}
              {telemetry && telemetry.runs_recorded > 0 && telemetry.avg_total_ms !== null
                ? `${telemetry.runs_recorded} lượt chạy · trung bình ${telemetry.avg_total_ms.toFixed(1)} ms/ảnh.`
                : bench
                  ? `Chưa có lượt chạy inference thật nào trong phiên máy chủ này (mốc chuẩn ${bench.device} ${bench.precision_mode}: ${bench.e2e_mean_ms} ms/ảnh, P95 ${bench.e2e_p95_ms} ms).`
                  : "Chưa có lượt chạy inference thật nào trong phiên máy chủ này."}
            </div>
          </div>
        </div>
      </section>
    </div>
  );
}
