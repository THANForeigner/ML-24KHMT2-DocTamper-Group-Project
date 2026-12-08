import { Component, type ErrorInfo, type ReactNode } from "react";

interface ErrorBoundaryProps {
  children: ReactNode;
}

interface ErrorBoundaryState {
  hasError: boolean;
}

export class ErrorBoundary extends Component<ErrorBoundaryProps, ErrorBoundaryState> {
  state: ErrorBoundaryState = { hasError: false };

  static getDerivedStateFromError(): ErrorBoundaryState {
    return { hasError: true };
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error("Uncaught UI error in DTD Explorer:", error, info.componentStack);
  }

  render() {
    if (this.state.hasError) {
      return (
        <main className="main-content" style={{ padding: "2rem" }}>
          <div className="block-container">
            <div className="panel panel-stack" role="alert">
              <span className="eyebrow">Khôi phục giao diện</span>
              <h2>Đã xảy ra lỗi hiển thị không mong muốn.</h2>
              <p className="lead">
                Phiên làm việc gặp sự cố ngoài dự kiến. Hãy tải lại trang để tiếp tục kiểm định.
              </p>
              <div>
                <button
                  type="button"
                  className="btn btn-primary"
                  onClick={() => window.location.reload()}
                >
                  Tải lại ứng dụng
                </button>
              </div>
            </div>
          </div>
        </main>
      );
    }
    return this.props.children;
  }
}
