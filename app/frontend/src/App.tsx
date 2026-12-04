import { useCallback, useEffect, useState } from "react";
import { fetchExperiments, fetchStatus } from "./api";
import { Sidebar } from "./components/Sidebar";
import { ExperimentsPage } from "./pages/ExperimentsPage";
import { InspectPage } from "./pages/InspectPage";
import { OverviewPage } from "./pages/OverviewPage";
import type { ExperimentsData, NavSection, SystemStatus } from "./types";

function parseHashSection(): NavSection {
  const hash = window.location.hash.replace(/^#\/?/, "").toLowerCase();
  if (hash === "inspect") return "inspect";
  if (hash === "experiments") return "experiments";
  return "overview";
}

export function App() {
  const [section, setSection] = useState<NavSection>(() => parseHashSection());
  const [collapsed, setCollapsed] = useState(false);
  const [status, setStatus] = useState<SystemStatus | null>(null);
  const [experiments, setExperiments] = useState<ExperimentsData | null>(null);
  const [selectedCheckpointId, setSelectedCheckpointId] = useState("dtd_vn_finetuned");
  const [loadError, setLoadError] = useState<string | null>(null);

  const navigate = useCallback((next: NavSection) => {
    setSection(next);
    const nextHash = `#${next}`;
    if (window.location.hash !== nextHash) {
      window.history.pushState(null, "", nextHash);
    }
    window.scrollTo({ top: 0, behavior: "smooth" });
  }, []);

  useEffect(() => {
    const onHashChange = () => setSection(parseHashSection());
    const onKeyDown = (e: KeyboardEvent) => {
      if (!e.altKey || e.ctrlKey || e.metaKey || e.shiftKey) return;
      if (e.key === "1") {
        e.preventDefault();
        navigate("overview");
      } else if (e.key === "2") {
        e.preventDefault();
        navigate("inspect");
      } else if (e.key === "3") {
        e.preventDefault();
        navigate("experiments");
      }
    };
    window.addEventListener("hashchange", onHashChange);
    window.addEventListener("keydown", onKeyDown);
    return () => {
      window.removeEventListener("hashchange", onHashChange);
      window.removeEventListener("keydown", onKeyDown);
    };
  }, [navigate]);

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
        onSelect={navigate}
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
              onNavigate={navigate}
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
