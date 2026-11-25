import { useMemo, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { MatchDetail, PossRow, clock, pattern, pct, useApi, vnDate } from "../api";
import { Card, ErrorBox, Loading, Seg, Tile, useTooltip } from "../components/ui";

type Filter = "all" | "shot" | "flagged" | "missed" | "false";

function Timeline({ d, onPick }: { d: MatchDetail; onPick: (p: PossRow) => void }) {
  const tt = useTooltip();
  const W = 1100, H = 250, pL = 44, pR = 12, pT = 14, pB = 34;
  const maxMin = Math.max(95, ...d.possessions.map((p) => p.minute + 1));
  const x = (m: number) => pL + (m / maxMin) * (W - pL - pR), y = (v: number) => H - pB - v * (H - pT - pB);
  const home = d.match.home_id;
  return (
    <>
      <svg className="chart" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Xác suất có sút của từng pha bóng theo thời gian trận đấu">
        {[0, 0.25, 0.5, 0.75, 1].map((t) => (
          <g key={t}><line x1={pL} x2={W - pR} y1={y(t)} y2={y(t)} stroke="var(--grid)" /><text x={pL - 8} y={y(t) + 4} textAnchor="end" className="num">{Math.round(t * 100)}%</text></g>
        ))}
        {[0, 15, 30, 45, 60, 75, 90].map((m) => <text key={m} x={x(m)} y={H - 12} textAnchor="middle" className="num">{m}'</text>)}
        <line x1={pL} x2={W - pR} y1={y(d.threshold)} y2={y(d.threshold)} stroke="var(--text-2)" strokeWidth={1.5} />
        <text x={W - pR} y={y(d.threshold) - 5} textAnchor="end">Ngưỡng báo “sẽ có sút” ({pct(d.threshold, 0)})</text>
        {d.possessions.map((p) => {
          const t = p.minute + p.second / 60, shot = p.y_true === 1, isHome = p.team_id === home;
          const tip = (
            <div><b>{clock(p.minute, p.second)}</b> · {isHome ? d.match.home : d.match.away}
              <div className="num">Mô hình: {pct(p.prob)} khả năng có sút</div>
              <div>Thực tế: {p.has_goal ? "ghi bàn" : shot ? "có sút" : "không sút"}</div>
              <div className="muted">{p.n_edges} đường chuyền · bấm để xem</div></div>
          );
          const common = { onMouseMove: (e: React.MouseEvent) => tt.show(e, tip), onMouseLeave: tt.hide, onClick: () => onPick(p), style: { cursor: "pointer" } };
          return shot
            ? <circle key={p.possession_id} cx={x(t)} cy={y(p.prob)} r={p.has_goal ? 6.5 : 5} fill={isHome ? "var(--s-mpnn)" : "var(--s-graphsage)"} stroke="var(--surface)" strokeWidth={1.5} {...common} />
            : <circle key={p.possession_id} cx={x(t)} cy={y(p.prob)} r={2.6} fill="var(--pass-muted)" opacity={0.75} {...common} />;
        })}
      </svg>
      <div className="legend" style={{ marginTop: 6 }}>
        <span><i className="dot" style={{ background: "var(--s-mpnn)" }} />Pha có sút — {d.match.home}</span>
        <span><i className="dot" style={{ background: "var(--s-graphsage)" }} />Pha có sút — {d.match.away}</span>
        <span><i className="dot" style={{ background: "var(--pass-muted)", width: 6, height: 6 }} />Pha không sút</span>
        <span>Chấm lớn hơn = ghi bàn</span>
      </div>
      {tt.node}
    </>
  );
}

export default function MatchPage() {
  const { matchId } = useParams();
  const { data, error } = useApi<MatchDetail>(`/api/matches/${matchId}`);
  const [filter, setFilter] = useState<Filter>("shot");
  const [team, setTeam] = useState<string>("");
  const nav = useNavigate();
  const rows = useMemo(() => (data?.possessions ?? []).filter((p) => {
    if (team && p.team_id !== Number(team)) return false;
    if (filter === "shot") return p.y_true === 1;
    if (filter === "flagged") return p.predicted === 1;
    if (filter === "missed") return p.y_true === 1 && p.predicted === 0;
    if (filter === "false") return p.y_true === 0 && p.predicted === 1;
    return true;
  }), [data, filter, team]);
  if (error) return <main className="page"><ErrorBox msg={error} /></main>;
  if (!data) return <main className="page"><Loading what="trận đấu" /></main>;
  const m = data.match;
  const go = (p: PossRow) => nav(`/tran-dau/${m.match_id}/pha/${p.possession_id}`);
  const tname = (id: number) => (id === m.home_id ? m.home : m.away);
  const all = data.possessions;
  const tp = all.filter((p) => p.y_true === 1 && p.predicted === 1).length, flagged = all.filter((p) => p.predicted === 1).length, shots = all.filter((p) => p.y_true === 1).length;

  return (
    <main className="page">
      <div className="page-head">
        <span className="small"><Link to="/tran-dau">← Tất cả trận đấu</Link></span>
        <h1>{m.home} <span className="num">{m.home_score} – {m.away_score}</span> {m.away}</h1>
        <p>Vòng {m.week} · {vnDate(m.date)}{m.stadium ? ` · ${m.stadium}` : ""}. Mô hình MPNN huấn luyện trên Ngoại hạng Anh chấm xác suất “kết thúc bằng cú sút” cho từng pha kiểm soát bóng của trận này.</p>
      </div>

      <div className="grid g4">
        <Tile label="Pha kiểm soát bóng" value={all.length} hint="Pha có từ 2 đường chuyền trở lên" />
        <Tile label="Pha thực sự có sút" value={shots} hint={`${pct(shots / all.length)} số pha`} />
        <Tile label="Mô hình báo “sẽ có sút”" value={flagged} hint={flagged ? `${tp} lần đúng (${pct(tp / flagged, 0)})` : "Không báo pha nào"} />
        <Tile label="Bắt được pha có sút" value={shots ? pct(tp / shots, 0) : "—"} hint={`${tp}/${shots} pha có sút được báo trước`} />
      </div>

      <Card title="Diễn biến trận đấu qua mắt mô hình" sub="Mỗi chấm là một pha kiểm soát bóng: càng cao nghĩa là mô hình càng tin pha đó dẫn tới cú sút. Mô hình tốt sẽ đẩy các chấm màu (pha có sút thật) lên trên.">
        <Timeline d={data} onPick={go} />
      </Card>

      <div className="grid g2">
        {[...data.team_stats].sort((a, b) => Number(b.team_id === m.home_id) - Number(a.team_id === m.home_id)).map((t) => (
          <Card key={t.team_id} title={t.team}>
            <dl className="kv">
              <dt>Pha kiểm soát bóng</dt><dd className="num">{t.n_possessions}</dd>
              <dt>Pha có sút (thực tế)</dt><dd className="num">{t.actual_shot_possessions}</dd>
              <dt>Mô hình báo “sẽ có sút”</dt><dd className="num">{t.flagged} pha, đúng {t.hits}</dd>
            </dl>
          </Card>
        ))}
      </div>

      <Card title="Danh sách pha bóng" sub="Bấm vào một pha để xem đường đi của bóng và lời giải thích của mô hình."
        right={<div className="controls">
          <select value={team} onChange={(e) => setTeam(e.target.value)} aria-label="Lọc theo đội">
            <option value="">Cả hai đội</option><option value={m.home_id}>{m.home}</option><option value={m.away_id}>{m.away}</option>
          </select>
          <Seg value={filter} onChange={setFilter} options={[{ v: "shot", label: "Có sút" }, { v: "flagged", label: "Mô hình báo" }, { v: "missed", label: "Bỏ sót" }, { v: "false", label: "Báo nhầm" }, { v: "all", label: "Tất cả" }]} />
        </div>}>
        <div className="table-wrap scroll">
          <table>
            <thead><tr><th className="r">Hiệp · phút</th><th>Đội</th><th>Tình huống</th><th className="r">Cầu thủ</th><th className="r">Đường chuyền</th><th>Xác suất có sút (mô hình)</th><th>Thực tế</th><th>Đánh giá</th></tr></thead>
            <tbody>
              {rows.map((p) => (
                <tr key={p.possession_id} className="click" tabIndex={0} onClick={() => go(p)} onKeyDown={(e) => e.key === "Enter" && go(p)}>
                  <td className="r"><span className="muted small">H{p.period}</span> {clock(p.minute, p.second)}</td>
                  <td>{tname(p.team_id)}</td>
                  <td className="muted">{pattern(p.play_pattern)}</td>
                  <td className="r">{p.n_nodes}</td>
                  <td className="r">{p.n_edges}</td>
                  <td><span className="bar-cell" style={{ width: Math.max(2, p.prob * 90) }} /><span className="num">{pct(p.prob)}</span></td>
                  <td>{p.has_goal ? <span className="badge accent">Ghi bàn</span> : p.y_true ? <span className="badge accent">Có sút{p.max_xg != null ? ` · xG ${p.max_xg.toFixed(2)}` : ""}</span> : <span className="muted">Không sút</span>}</td>
                  <td>{p.predicted === p.y_true ? <span className="badge good">Đúng</span> : p.y_true ? <span className="badge bad">Bỏ sót</span> : <span className="badge bad">Báo nhầm</span>}</td>
                </tr>
              ))}
              {!rows.length && <tr><td colSpan={8} className="muted">Không có pha bóng nào khớp bộ lọc.</td></tr>}
            </tbody>
          </table>
        </div>
      </Card>
    </main>
  );
}
