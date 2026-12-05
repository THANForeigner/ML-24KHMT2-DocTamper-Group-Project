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

export function ExperimentsPage({
  experiments,
  status,
  loadError,
  onRetry,
}: ExperimentsPageProps) {
  const [metric, setMetric] = useState<MetricKey>("f1");
  const [reproTab, setReproTab] = useState<ReproTab>("table3");
  const [density, setDensity] = useState<TableDensity>("comfortable");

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
  const repro = experiments.reproduction_cvpr2023;
  const telemetry = status?.telemetry;

  return (
    <div className={`fade-in${density === "compact" ? " density-compact" : ""}`}>
      <header className="page-header stagger-1">
        <span className="eyebrow">Bảng đối chiếu · 03 / 03</span>
        <h1>Đặt các thực nghiệm cạnh nhau.</h1>
        <p className="lead">
          Tổng hợp toàn bộ số liệu thực nghiệm trích trực tiếp từ hai notebook của nhóm trên
          VN-DocTampered và bộ DocTamperV1 (CVPR 2023).
        </p>
      </header>

      <div className="callout callout-warn stagger-2" style={{ marginBottom: "1.5rem" }}>
        <strong>Lưu ý giao thức tính chỉ số:</strong> Số liệu tái lập CVPR 2023 dùng giao thức đánh
        giá gốc từ <code className="code-inline">qcf-568/DocTamper</code>, trong khi notebook tiếng
        Việt tổng hợp pixel TP/FP/FN toàn cục trên tập test. Không so sánh trực tiếp giá trị giữa
        hai giao thức như thể tương đương.
      </div>

      {/* SECTION 01: VN PRETRAINED VS FINETUNED */}
      <section className="panel panel-stack" style={{ marginBottom: "1.5rem" }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: "1rem", flexWrap: "wrap" }}>
          <div>
            <span className="card-index">01 / VN-DOCTAMPERED · 815 ẢNH TEST</span>
            <h2>Zero-shot Pretrained so với Fine-tuned DTD</h2>
            <p className="caption">
              Cùng tập test cố định ({experiments.dataset_vn.total_triplets.toLocaleString("vi-VN")}{" "}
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
            <span className="metric-value">Generation</span>
            <span className="metric-sub">IoU 0.1951 → 0.7335 · F1 0.3265 → 0.8463</span>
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

      {/* SECTION 02: ROBUSTNESS & FALSE POSITIVES */}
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
            <h3>Phân tích báo động giả trên ảnh sạch</h3>
            <p className="caption">{experiments.vn_clean_fpr.evaluated_checkpoint}</p>
          </div>

          <div className="grid-2">
            <div className="metric-card">
              <span className="metric-label">Pixel-level FPR</span>
              <span className="metric-value">
                {experiments.vn_clean_fpr.pixel_level_fpr_percent.toFixed(4)}%
              </span>
              <span className="metric-sub">Trên toàn bộ 815 ảnh gốc</span>
            </div>
            <div className="metric-card warn">
              <span className="metric-label">Image-level FPR</span>
              <span className="metric-value">
                {experiments.vn_clean_fpr.image_level_fpr_percent_gt_01pct.toFixed(2)}%
              </span>
              <span className="metric-sub">
                {experiments.vn_clean_fpr.image_level_fp_count_gt_01pct} /{" "}
                {experiments.vn_clean_fpr.total_clean_images} ảnh (&gt;0.1% diện tích)
              </span>
            </div>
          </div>

          <div className="callout callout-warn" style={{ fontSize: "0.86rem" }}>
            {experiments.vn_clean_fpr.caveat}
          </div>

          <div>
            <span className="card-index">PHÂN BỐ TẬP VN-DOCTAMPERED</span>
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

      {/* SECTION 03: TRAINING CURVE */}
      <section className="panel panel-stack" style={{ marginBottom: "1.5rem" }}>
        <div>
          <span className="card-index">04 / QUÁ TRÌNH HUẤN LUYỆN (30 EPOCH)</span>
          <h2>Diễn biến Train Loss, Val IoU và Val F1 trên VN-DocTampered</h2>
          <p className="caption">
            Checkpoint <code className="code-inline">best_dtd_vn.pth</code> được chọn trên tập
            validation tại Epoch 27 (Val F1 = 0.7016, Val IoU = 0.5404), không sử dụng tập test để
            chọn mô hình.
          </p>
        </div>
        <TrainingCurveChart history={experiments.vn_training_history} />
      </section>

      {/* SECTION 04: CVPR 2023 REPRODUCTION */}
      <section className="panel panel-stack" style={{ marginBottom: "1.5rem" }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: "1rem", flexWrap: "wrap" }}>
          <div>
            <span className="card-index">05 / TÁI LẬP PAPER CVPR 2023</span>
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

      {/* SECTION 05: APPLICATION CONTRIBUTION & LIVE TELEMETRY */}
      <section className="panel panel-stack">
        <div>
          <span className="card-index">06 / ĐÓNG GÓP ỨNG DỤNG &amp; ĐO LƯỜNG THỰC TẾ</span>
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
                : "Chưa có lượt chạy inference thật nào trong phiên máy chủ này (thông lượng tham chiếu trên A100-80GB ở batch=6 là ~65 ảnh/giây)."}
            </div>
          </div>
        </div>
      </section>
    </div>
  );
}
