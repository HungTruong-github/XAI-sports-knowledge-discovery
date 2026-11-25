import { useEffect, useMemo, useState } from "react";
import { useSearchParams } from "react-router-dom";
import { Match, Network, Team, useApi, vnDate } from "../api";
import { Pitch } from "../components/Pitch";
import { Card, ErrorBox, Loading, useTooltip } from "../components/ui";

export default function NetworkPage() {
  const [sp, setSp] = useSearchParams();
  const teams = useApi<Team[]>("/api/teams");
  const matches = useApi<Match[]>("/api/matches");
  const team = sp.get("doi") ?? "";
  const matchId = sp.get("tran") ?? "";
  const [minLinks, setMinLinks] = useState(3);
  const tt = useTooltip();

  const teamMatches = useMemo(() => (matches.data ?? []).filter((m) => team && (m.home_id === Number(team) || m.away_id === Number(team))), [matches.data, team]);
  useEffect(() => {
    if (teams.data && !team) setSp({ doi: String(teams.data.find((t) => t.name === "Barcelona")?.id ?? teams.data[0].id) }, { replace: true });
  }, [teams.data, team, setSp]);
  useEffect(() => {
    if (team && teamMatches.length && !teamMatches.some((m) => String(m.match_id) === matchId)) setSp({ doi: team, tran: String(teamMatches[0].match_id) }, { replace: true });
  }, [team, teamMatches, matchId, setSp]);

  const ready = team && matchId && teamMatches.some((m) => String(m.match_id) === matchId);
  const net = useApi<Network>(ready ? `/api/teams/${team}/network?match_id=${matchId}` : null);
  const err = teams.error ?? matches.error ?? net.error;
  if (err) return <main className="page"><ErrorBox msg={err} /></main>;
  if (!teams.data || !matches.data) return <main className="page"><Loading /></main>;

  const n = net.data;
  const byId = new Map((n?.nodes ?? []).map((x) => [x.id, x]));
  const links = (n?.links ?? []).filter((l) => l.n >= minLinks && byId.has(l.src) && byId.has(l.dst));
  const maxN = Math.max(1, ...links.map((l) => l.n));
  const maxTouch = Math.max(1, ...(n?.nodes ?? []).map((x) => x.made + x.received));

  return (
    <main className="page">
      <div className="page-head">
        <h1>Mạng chuyền bóng</h1>
        <p>Dữ liệu thô mà mô hình học từ đó: ai chuyền cho ai, ở đâu trên sân. Mỗi vòng tròn là một cầu thủ đặt tại vị trí trung bình khi chạm bóng; đường nối càng dày thì hai người chuyền cho nhau càng nhiều.</p>
      </div>
      <Card>
        <div className="controls" style={{ marginBottom: 14 }}>
          <label className="field">Đội
            <select value={team} onChange={(e) => setSp({ doi: e.target.value })}>{teams.data.map((t) => <option key={t.id} value={t.id}>{t.name}</option>)}</select>
          </label>
          <label className="field">Trận đấu
            <select value={matchId} onChange={(e) => setSp({ doi: team, tran: e.target.value })}>
              {teamMatches.map((m) => <option key={m.match_id} value={m.match_id}>Vòng {m.week} · {vnDate(m.date)} · {m.home} {m.home_score}–{m.away_score} {m.away}</option>)}
            </select>
          </label>
          <label className="field">Chỉ hiện cặp có ít nhất
            <select value={minLinks} onChange={(e) => setMinLinks(Number(e.target.value))}>{[1, 2, 3, 5, 8].map((v) => <option key={v} value={v}>{v} đường chuyền</option>)}</select>
          </label>
        </div>
        {!n ? <Loading what="mạng chuyền bóng" /> : (
          <div className="grid split">
            <div>
              <Pitch>
                {links.map((l) => {
                  const a = byId.get(l.src)!, b = byId.get(l.dst)!;
                  return <line key={`${l.src}-${l.dst}`} x1={a.x} y1={a.y} x2={b.x} y2={b.y} stroke="var(--pass)" strokeWidth={0.3 + 1.6 * (l.n / maxN)} opacity={0.25 + 0.6 * (l.n / maxN)} strokeLinecap="round"
                    onMouseMove={(e) => tt.show(e, <div><b>{a.name} → {b.name}</b><div className="num">{l.n} đường chuyền</div></div>)} onMouseLeave={tt.hide} />;
                })}
                {n.nodes.map((x) => (
                  <g key={x.id} onMouseMove={(e) => tt.show(e, <div><b>{x.name}</b>{x.jersey != null ? ` · số ${x.jersey}` : ""}<div className="num">Chuyền đi: {x.made} · Nhận: {x.received}</div></div>)} onMouseLeave={tt.hide}>
                    <circle cx={x.x} cy={x.y} r={1.6 + 2.2 * Math.sqrt((x.made + x.received) / maxTouch)} fill="var(--pass)" stroke="var(--surface)" strokeWidth={0.5} />
                    <text x={x.x} y={x.y + 1} textAnchor="middle" style={{ fontSize: 2.6, fontWeight: 700, fill: "#fff" }}>{x.jersey ?? ""}</text>
                    <text x={x.x} y={x.y - 4.6} textAnchor="middle" style={{ fontSize: 2.5, fill: "var(--text)", paintOrder: "stroke", stroke: "var(--pitch)", strokeWidth: 0.7, strokeLinejoin: "round" }}>{x.name.split(" ").slice(-1)[0]}</text>
                  </g>
                ))}
              </Pitch>
              <p className="small muted" style={{ marginTop: 8 }}>{n.team} trong trận {n.match.home} {n.match.home_score}–{n.match.away_score} {n.match.away}: {n.n_passes} đường chuyền thành công thuộc các pha kiểm soát bóng đã phân tích. Đội luôn được vẽ tấn công sang phải.</p>
            </div>
            <div className="table-wrap scroll">
              <table>
                <thead><tr><th className="r">Số áo</th><th>Cầu thủ</th><th className="r">Chuyền đi</th><th className="r">Nhận</th></tr></thead>
                <tbody>
                  {[...n.nodes].sort((a, b) => b.made + b.received - (a.made + a.received)).map((x) => (
                    <tr key={x.id}><td className="r">{x.jersey ?? "—"}</td><td>{x.name}</td><td className="r">{x.made}</td><td className="r">{x.received}</td></tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </Card>
      {tt.node}
    </main>
  );
}
