import { useCallback, useEffect, useState } from "react";
import { fetchExperiments, fetchStatus } from "./api";
import { Sidebar } from "./components/Sidebar";
import { ExperimentsPage } from "./pages/ExperimentsPage";
import { InspectPage } from "./pages/InspectPage";
import { OverviewPage } from "./pages/OverviewPage";
import type { ExperimentsData, NavSection, SystemStatus } from "./types";

export function App() {
  const [section, setSection] = useState<NavSection>("overview");
  const [collapsed, setCollapsed] = useState(false);
  const [status, setStatus] = useState<SystemStatus | null>(null);
  const [experiments, setExperiments] = useState<ExperimentsData | null>(null);
  const [selectedCheckpointId, setSelectedCheckpointId] = useState("dtd_vn_finetuned");
  const [loadError, setLoadError] = useState<string | null>(null);

  const refreshStatus = useCallback(async () => {
    try {
      const nextStatus = await fetchStatus();
      setStatus(nextStatus);
      setLoadError(null);
    } catch {
      setLoadError(
        "Không thể kết nối tới FastAPI backend (http://127.0.0.1:8000). Hãy khởi chạy máy chủ API trước khi sử dụng.",
      );
    }
  }, []);

  useEffect(() => {
    void refreshStatus();
    void fetchExperiments()
      .then((data) => setExperiments(data))
      .catch(() => {
        setLoadError((prev) => prev ?? "Không thể tải dữ liệu thực nghiệm từ FastAPI backend.");
      });
  }, [refreshStatus]);

  return (
    <div className="app-shell">
      <Sidebar
        active={section}
        onSelect={setSection}
        collapsed={collapsed}
        onToggleCollapse={() => setCollapsed((v) => !v)}
        readyCount={status?.ready_checkpoints ?? 0}
        totalCount={status?.total_checkpoints ?? 2}
      />

      <main className="main-content">
        <div className="block-container">
          {loadError && (
            <div className="callout callout-danger" role="alert" style={{ marginBottom: "1.25rem" }}>
              <strong>Lỗi kết nối API:</strong> {loadError}
            </div>
          )}

          {section === "overview" && (
            <OverviewPage
              status={status}
              experiments={experiments}
              onNavigate={setSection}
              onSelectCheckpoint={setSelectedCheckpointId}
            />
          )}

          {section === "inspect" && (
            <InspectPage
              status={status}
              selectedCheckpointId={selectedCheckpointId}
              onSelectCheckpointId={setSelectedCheckpointId}
              onRefreshStatus={() => void refreshStatus()}
            />
          )}

          {section === "experiments" && (
            <ExperimentsPage experiments={experiments} status={status} />
          )}
        </div>
      </main>
    </div>
  );
}

export default App;
