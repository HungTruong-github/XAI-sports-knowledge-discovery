import { useEffect, useState } from "react";
import { Link, NavLink, Route, Routes, useLocation } from "react-router-dom";
import Overview from "./pages/Overview";
import Models from "./pages/Models";
import Matches from "./pages/Matches";
import MatchPage from "./pages/MatchPage";
import PossessionPage from "./pages/PossessionPage";
import Players from "./pages/Players";
import NetworkPage from "./pages/NetworkPage";
import Method from "./pages/Method";

const NAV = [
  { to: "/", label: "Tổng quan", end: true },
  { to: "/mo-hinh", label: "Mô hình" },
  { to: "/tran-dau", label: "Trận đấu" },
  { to: "/cau-thu", label: "Cầu thủ" },
  { to: "/mang-chuyen", label: "Mạng chuyền bóng" },
  { to: "/phuong-phap", label: "Phương pháp & kiểm chứng" },
];

function useTheme() {
  const [theme, setTheme] = useState<string>(() => {
    try { return localStorage.getItem("theme") ?? ""; } catch { return ""; }
  });
  useEffect(() => {
    if (theme) document.documentElement.setAttribute("data-theme", theme);
    else document.documentElement.removeAttribute("data-theme");
    try { theme ? localStorage.setItem("theme", theme) : localStorage.removeItem("theme"); } catch { /* bỏ qua */ }
  }, [theme]);
  const isDark = theme ? theme === "dark" : window.matchMedia("(prefers-color-scheme: dark)").matches;
  return { isDark, toggle: () => setTheme(isDark ? "light" : "dark") };
}

export default function App() {
  const { isDark, toggle } = useTheme();
  const loc = useLocation();
  useEffect(() => { window.scrollTo(0, 0); }, [loc.pathname]);
  return (
    <>
      <header className="topbar">
        <div className="topbar-inner">
          <Link to="/" className="brand">
            <span className="brand-mark">
              <svg width="16" height="16" viewBox="0 0 16 16"><circle cx="4" cy="11.5" r="2.2" fill="#fff" /><circle cx="12" cy="4.5" r="2.2" fill="#fff" /><path d="M5.6 10 10.4 6" stroke="#fff" strokeWidth="1.6" strokeLinecap="round" /></svg>
            </span>
            XAI Football
          </Link>
          <nav className="nav">
            {NAV.map((n) => <NavLink key={n.to} to={n.to} end={n.end}>{n.label}</NavLink>)}
          </nav>
          <button className="icon-btn" onClick={toggle} aria-label="Đổi giao diện sáng/tối">{isDark ? "Sáng" : "Tối"}</button>
        </div>
      </header>
      <Routes>
        <Route path="/" element={<Overview />} />
        <Route path="/mo-hinh" element={<Models />} />
        <Route path="/tran-dau" element={<Matches />} />
        <Route path="/tran-dau/:matchId" element={<MatchPage />} />
        <Route path="/tran-dau/:matchId/pha/:possessionId" element={<PossessionPage />} />
        <Route path="/cau-thu" element={<Players />} />
        <Route path="/mang-chuyen" element={<NetworkPage />} />
        <Route path="/phuong-phap" element={<Method />} />
        <Route path="*" element={<main className="page"><div className="state">Không tìm thấy trang. <Link to="/">Về trang tổng quan</Link></div></main>} />
      </Routes>
      <footer className="footer">
        Dữ liệu: StatsBomb Open Data (Premier League 2015/16, La Liga 2015/16). Mô hình chỉ được huấn luyện trên Premier League; La Liga chỉ dùng để kiểm thử.
      </footer>
    </>
  );
}
