import type { ReactNode } from "react";
import type { NavSection } from "../types";

interface SidebarProps {
  active: NavSection;
  onSelect: (section: NavSection) => void;
  collapsed: boolean;
  onToggleCollapse: () => void;
  readyCount: number;
  totalCount: number;
}

const NAV_ITEMS: Array<{
  id: NavSection;
  label: string;
  shortLabel: string;
  icon: ReactNode;
}> = [
  {
    id: "overview",
    label: "Tổng quan",
    shortLabel: "Tổng quan",
    icon: (
      <svg className="nav-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true">
        <rect x="3" y="3" width="7" height="7" rx="1.5" />
        <rect x="14" y="3" width="7" height="7" rx="1.5" />
        <rect x="3" y="14" width="7" height="7" rx="1.5" />
        <rect x="14" y="14" width="7" height="7" rx="1.5" />
      </svg>
    ),
  },
  {
    id: "inspect",
    label: "Kiểm định tài liệu",
    shortLabel: "Kiểm định",
    icon: (
      <svg className="nav-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true">
        <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z" />
        <polyline points="14 2 14 8 20 8" />
        <circle cx="11.5" cy="14.5" r="2.5" />
        <line x1="13.5" y1="16.5" x2="16" y2="19" />
      </svg>
    ),
  },
  {
    id: "experiments",
    label: "So sánh thực nghiệm",
    shortLabel: "So sánh",
    icon: (
      <svg className="nav-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true">
        <line x1="18" y1="20" x2="18" y2="10" />
        <line x1="12" y1="20" x2="12" y2="4" />
        <line x1="6" y1="20" x2="6" y2="14" />
      </svg>
    ),
  },
];

export function Sidebar({
  active,
  onSelect,
  collapsed,
  onToggleCollapse,
  readyCount,
  totalCount,
}: SidebarProps) {
  const statusText = `${readyCount} / ${totalCount} checkpoint sẵn sàng`;

  return (
    <aside className={`sidebar${collapsed ? " collapsed" : ""}`} aria-label="Điều hướng chính">
      <div className="sidebar-top">
        <div className="sidebar-brand">
          <span className="brand-mark" aria-hidden="true">
            D
          </span>
          {!collapsed && (
            <div>
              <strong>DTD / VN</strong>
              <small>FORGERY EXPLORER</small>
            </div>
          )}
        </div>
        <button
          type="button"
          className="collapse-btn"
          onClick={onToggleCollapse}
          title={collapsed ? "Mở rộng thanh điều hướng" : "Thu gọn thanh điều hướng"}
          aria-label={collapsed ? "Mở rộng thanh điều hướng" : "Thu gọn thanh điều hướng"}
          aria-expanded={!collapsed}
        >
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true">
            {collapsed ? <polyline points="9 18 15 12 9 6" /> : <polyline points="15 18 9 12 15 6" />}
          </svg>
        </button>
      </div>

      {!collapsed && <p className="nav-label">Khám phá</p>}

      <nav className="nav-list" aria-label="Các trang chức năng">
        {NAV_ITEMS.map((item) => {
          const isActive = active === item.id;
          return (
            <button
              key={item.id}
              type="button"
              className={`nav-item${isActive ? " active" : ""}`}
              onClick={() => onSelect(item.id)}
              aria-current={isActive ? "page" : undefined}
              title={item.label}
              aria-label={item.label}
            >
              {item.icon}
              {!collapsed && (
                <>
                  <span className="nav-label-full">{item.label}</span>
                  <span className="nav-label-short">{item.shortLabel}</span>
                </>
              )}
            </button>
          );
        })}
      </nav>

      <div className="sidebar-footer">
        <div className="sidebar-status-pill" title={statusText} aria-label={statusText}>
          <span className={`status-indicator${readyCount > 0 ? " ready" : ""}`} aria-hidden="true" />
          {!collapsed && <span>{statusText}</span>}
        </div>
      </div>
    </aside>
  );
}
