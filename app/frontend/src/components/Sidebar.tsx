import type { ReactNode } from "react";
import type { NavSection } from "../types";
import {
  IconBars,
  IconChevronLeft,
  IconChevronRight,
  IconDocSearch,
  IconGrid,
} from "./Icons";

interface SidebarProps {
  active: NavSection;
  onSelect: (section: NavSection) => void;
  collapsed: boolean;
  onToggleCollapse: () => void;
  readyCount: number;
  totalCount: number;
  statusLoaded?: boolean;
  statusError?: string | null;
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
    icon: <IconGrid className="nav-icon" />,
  },
  {
    id: "inspect",
    label: "Kiểm định tài liệu",
    shortLabel: "Kiểm định",
    icon: <IconDocSearch className="nav-icon" />,
  },
  {
    id: "experiments",
    label: "So sánh thực nghiệm",
    shortLabel: "So sánh",
    icon: <IconBars className="nav-icon" />,
  },
];

export function Sidebar({
  active,
  onSelect,
  collapsed,
  onToggleCollapse,
  readyCount,
  totalCount,
  statusLoaded = false,
  statusError = null,
}: SidebarProps) {
  const statusText = statusLoaded
    ? `${readyCount} / ${totalCount} checkpoint sẵn sàng`
    : statusError
      ? "Mất kết nối API"
      : "Đang kiểm tra trạng thái...";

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
          {collapsed ? (
            <IconChevronRight width={16} height={16} />
          ) : (
            <IconChevronLeft width={16} height={16} />
          )}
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
