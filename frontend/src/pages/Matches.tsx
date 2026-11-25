import { useMemo, useState } from "react";
import { useNavigate } from "react-router-dom";
import { Match, Team, nf, useApi, vnDate } from "../api";
import { Card, ErrorBox, Loading } from "../components/ui";

export default function Matches() {
  const teams = useApi<Team[]>("/api/teams");
  const matches = useApi<Match[]>("/api/matches");
  const [team, setTeam] = useState<string>("");
  const [week, setWeek] = useState<string>("");
  const nav = useNavigate();
  const rows = useMemo(() => (matches.data ?? []).filter((m) =>
    (!team || m.home_id === Number(team) || m.away_id === Number(team)) && (!week || m.week === Number(week))), [matches.data, team, week]);
  const err = teams.error ?? matches.error;
  if (err) return <main className="page"><ErrorBox msg={err} /></main>;
  if (!teams.data || !matches.data) return <main className="page"><Loading /></main>;
  return (
    <main className="page">
      <div className="page-head">
        <h1>Trận đấu La Liga 2015/16</h1>
        <p>Chọn một trận để xem mô hình (huấn luyện trên Ngoại hạng Anh) chấm điểm từng pha kiểm soát bóng, rồi mở từng pha để xem vì sao.</p>
      </div>
      <Card>
        <div className="controls" style={{ marginBottom: 14 }}>
          <label className="field">Đội
            <select value={team} onChange={(e) => setTeam(e.target.value)}>
              <option value="">Tất cả 20 đội</option>
              {teams.data.map((t) => <option key={t.id} value={t.id}>{t.name}</option>)}
            </select>
          </label>
          <label className="field">Vòng đấu
            <select value={week} onChange={(e) => setWeek(e.target.value)}>
              <option value="">Tất cả 38 vòng</option>
              {Array.from({ length: 38 }, (_, i) => <option key={i + 1} value={i + 1}>Vòng {i + 1}</option>)}
            </select>
          </label>
          <span className="muted small" style={{ alignSelf: "flex-end", paddingBottom: 7 }}>{nf(rows.length)} trận</span>
        </div>
        <div className="table-wrap scroll">
          <table>
            <thead><tr><th>Ngày</th><th className="r">Vòng</th><th className="r">Chủ nhà</th><th style={{ textAlign: "center" }}>Tỉ số</th><th>Khách</th><th className="r">Pha kiểm soát bóng</th><th className="r">Pha có sút</th></tr></thead>
            <tbody>
              {rows.map((m) => (
                <tr key={m.match_id} className="click" tabIndex={0} onClick={() => nav(`/tran-dau/${m.match_id}`)} onKeyDown={(e) => e.key === "Enter" && nav(`/tran-dau/${m.match_id}`)}>
                  <td className="num">{vnDate(m.date)}</td>
                  <td className="r">{m.week}</td>
                  <td className="r">{m.home}</td>
                  <td className="num" style={{ textAlign: "center", fontWeight: 650 }}>{m.home_score} – {m.away_score}</td>
                  <td>{m.away}</td>
                  <td className="r">{m.n_possessions}</td>
                  <td className="r">{m.n_shot_possessions}</td>
                </tr>
              ))}
              {!rows.length && <tr><td colSpan={7} className="muted">Không có trận nào khớp bộ lọc.</td></tr>}
            </tbody>
          </table>
        </div>
      </Card>
    </main>
  );
}
