import { DtdPipelineGraphic, IconArrowRight } from "../components/Icons";
import type { ExperimentsData, NavSection, SystemStatus } from "../types";

interface OverviewPageProps {
  status: SystemStatus | null;
  statusError?: string | null;
  experiments: ExperimentsData | null;
  onNavigate: (section: NavSection) => void;
  onSelectCheckpoint: (checkpointId: string) => void;
  onRetryStatus?: () => void;
}

export function OverviewPage({
  status,
  statusError = null,
  experiments,
  onNavigate,
  onSelectCheckpoint,
  onRetryStatus,
}: OverviewPageProps) {
  const readyCount = status?.ready_checkpoints ?? 0;
  const totalCount = status?.total_checkpoints ?? 2;
  const checkpoints = status?.checkpoints ?? [];
  const anyBackboneHashMismatch = Object.values(status?.runtime.backbones ?? {}).some(
    (b) => b.present && b.sha256_verified === false,
  );
  const vnTestCount = experiments?.dataset_vn.splits.find((s) => s.split === "test")?.All ?? 815;
  const reproImages = experiments?.reproduction_cvpr2023.total_images_per_qf ?? 50000;

  return (
    <div>
      <section className="hero stagger-1" aria-label="Giới thiệu phòng thí nghiệm DocTamper">
        <div className="hero-grid" aria-hidden="true" />
        <div className="hero-content">
          <div className="hero-kicker">
            <span className="status-dot" aria-hidden="true" />
            INTERACTIVE DOCUMENT FORENSICS LAB · 24KHMT2
          </div>
          <h1>
            Tín hiệu JPEG
            <br />
            <em>kể chuyện giả mạo.</em>
          </h1>
          <p>
            Tải lên một ảnh tài liệu. So sánh trực tiếp mô hình DTD gốc CVPR 2023 và bản
            fine-tune tiếng Việt. Quan sát dấu vết chỉnh sửa trên cả miền ảnh RGB và hệ số DCT.
          </p>
          <div className="hero-line" aria-hidden="true" />
          <div className="hero-bottom">
            <span>HỖ TRỢ SÀNG LỌC PHÁP Y TÀI LIỆU, KHÔNG PHẢI KẾT LUẬN PHÁP LÝ</span>
            <span>01 / 03</span>
          </div>
        </div>
      </section>

      <section className="stats-strip stagger-2" aria-label="Thông số tổng quan">
        <div>
          {status ? (
            <>
              <strong>
                {String(readyCount).padStart(2, "0")}
                <span> / {String(totalCount).padStart(2, "0")}</span>
              </strong>
              <small>CHECKPOINT SẴN SÀNG</small>
            </>
          ) : (
            <>
              <strong>{statusError ? "—" : "…"}</strong>
              <small>{statusError ? "MẤT KẾT NỐI API" : "ĐANG KIỂM TRA CHECKPOINT"}</small>
            </>
          )}
        </div>
        <div>
          <strong>{vnTestCount.toLocaleString("vi-VN")}</strong>
          <small>ẢNH KIỂM THỬ TIẾNG VIỆT</small>
        </div>
        <div>
          <strong>{reproImages.toLocaleString("vi-VN")}</strong>
          <small>ẢNH TÁI LẬP DOCTAMPER V1</small>
        </div>
      </section>

      <section className="section-block stagger-3">
        <div className="section-header">
          <span className="eyebrow">Lộ trình / 01</span>
          <h2>Bắt đầu từ một tài liệu hoặc bảng thực nghiệm</h2>
          <p className="lead">
            Kiểm định trực tiếp ảnh chứng từ khi đã cài trọng số DTD, hoặc đối chiếu đầy đủ các
            chỉ số đã thực nghiệm trên VN-DocTampered và DocTamperV1.
          </p>
        </div>

        <div className="grid-2">
          <article className="panel panel-stack panel-interactive">
            <span className="card-index">01 — INSPECT</span>
            <h3>Kiểm định tài liệu</h3>
            <p className="section-note">
              Tải lên ảnh JPEG/PNG/WEBP, chọn checkpoint, chỉnh ngưỡng xác suất và xem bản đồ nhiệt
              cùng mặt nạ vùng nghi ngờ chỉnh sửa.
            </p>
            <div className="panel-actions">
              <button
                type="button"
                className="btn btn-primary btn-full"
                onClick={() => onNavigate("inspect")}
              >
                <span>Mở phòng thí nghiệm kiểm định</span>
                <IconArrowRight className="btn-arrow" />
              </button>
            </div>
          </article>

          <article className="panel panel-stack panel-interactive">
            <span className="card-index">02 — COMPARE</span>
            <h3>So sánh thực nghiệm</h3>
            <p className="section-note">
              Đối chiếu Pretrained vs Fine-tuned trên 815 ảnh tiếng Việt, kiểm tra độ bền nén JPEG,
              báo động giả trên ảnh sạch và Bảng 3, 5, 7 CVPR 2023.
            </p>
            <div className="panel-actions">
              <button
                type="button"
                className="btn btn-secondary btn-full"
                onClick={() => onNavigate("experiments")}
              >
                <span>Xem bảng đối chiếu thực nghiệm</span>
                <IconArrowRight className="btn-arrow" />
              </button>
            </div>
          </article>
        </div>
      </section>

      <section className="section-block stagger-3">
        <div className="panel panel-stack">
          <div>
            <span className="card-index">KIẾN TRÚC HAI NHÁNH DTD · CVPR 2023</span>
            <h3>Cách hệ thống kết hợp ảnh RGB và hệ số nén JPEG DCT</h3>
            <p className="section-note" style={{ marginTop: "0.35rem" }}>
              Ảnh đầu vào được chia ô 512×512 (bước nhảy 384 px) và đi song song qua Swin
              Transformer (kênh RGB) cùng nhánh VPH đọc hệ số DCT 8×8 và bảng lượng tử hóa.
            </p>
          </div>
          <DtdPipelineGraphic />
        </div>
      </section>

      <section className="section-block stagger-3">
        <div className="section-header">
          <span className="eyebrow">Bộ sưu tập / 02</span>
          <h2>Hai checkpoint trong hệ thống DTD</h2>
          <p className="lead">
            Cùng kiến trúc hai nhánh Swin Transformer (RGB) + VPH (DCT &amp; Quantization Table),
            khác biệt ở miền dữ liệu huấn luyện và khả năng tổng quát hóa trên văn bản tiếng Việt.
          </p>
        </div>

        {checkpoints.length > 0 ? (
          <div className="grid-2">
            {checkpoints.map((ckpt, idx) => {
              const hashMismatch =
                (ckpt.checkpoint_present && ckpt.sha256_verified === false) ||
                anyBackboneHashMismatch;
              return (
              <article key={ckpt.id} className="panel panel-stack panel-interactive">
                <div style={{ display: "flex", justifyContent: "space-between", gap: "0.5rem 0.75rem", alignItems: "center", flexWrap: "wrap" }}>
                  <span className="card-index" style={{ marginBottom: 0 }}>
                    0{idx + 1} / CHECKPOINT
                  </span>
                  <span className={`badge ${ckpt.ready ? "badge-ready" : "badge-missing"}`}>
                    {ckpt.ready
                      ? "Sẵn sàng inference"
                      : hashMismatch
                        ? "Sai SHA-256"
                        : "Thiếu trọng số / môi trường"}
                  </span>
                </div>
                <h3>{ckpt.name}</h3>
                <p className="section-note">{ckpt.description}</p>
                <div className="meta-grid">
                  <div className="meta-item">
                    <span>Tệp trọng số</span>
                    <strong>
                      <code className="code-inline">{ckpt.filename}</code>
                    </strong>
                  </div>
                  <div className="meta-item">
                    <span>Tóm tắt đánh giá</span>
                    <strong>{ckpt.test_summary}</strong>
                  </div>
                </div>
                <div className="panel-actions">
                  <button
                    type="button"
                    className="btn btn-secondary btn-sm"
                    onClick={() => {
                      onSelectCheckpoint(ckpt.id);
                      onNavigate("inspect");
                    }}
                  >
                    <span>Chọn để kiểm định</span>
                    <IconArrowRight className="btn-arrow" />
                  </button>
                </div>
              </article>
              );
            })}
          </div>
        ) : statusError ? (
          <div className="callout callout-danger" role="alert">
            <strong>Không thể tải danh sách checkpoint DTD:</strong> {statusError}
            {onRetryStatus && (
              <div style={{ marginTop: "0.75rem" }}>
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  onClick={onRetryStatus}
                >
                  Thử kết nối lại
                </button>
              </div>
            )}
          </div>
        ) : (
          <div className="grid-2" aria-busy="true" aria-label="Đang tải danh sách checkpoint">
            {[0, 1].map((idx) => (
              <div key={idx} className="panel panel-stack">
                <div className="skeleton-line" style={{ width: "42%" }} />
                <div className="skeleton-line" style={{ width: "75%", height: "1.35rem" }} />
                <div className="skeleton-line" style={{ width: "92%" }} />
              </div>
            ))}
          </div>
        )}
      </section>

      <section className="section-block stagger-3">
        <div className="callout">
          <strong>Lưu ý khoa học:</strong> Kết quả kiểm định từ DTD phản ánh dấu hiệu bất thường
          trên miền ảnh RGB và hệ số nén JPEG DCT, không thay thế giám định pháp y chính thức.
          Trên tập 815 ảnh sạch tiếng Việt, bản Fine-tuned ghi nhận tỷ lệ báo động giả mức ảnh
          là <strong>12.27%</strong> ở ngưỡng diện tích &gt;0.1%.
        </div>
      </section>
    </div>
  );
}
