import { useMemo, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { Explanation, MODEL_COLOR, MODEL_LABEL, MODEL_ORDER, MatchDetail, ModelKey, Possession, clock, outcome, pattern, pct, signed, useApi } from "../api";
import { Pitch } from "../components/Pitch";
import { Card, ErrorBox, Loading, Seg, useTooltip } from "../components/ui";

const HEIGHT: Record<string, string> = { ground: "sệt", low: "tầm thấp", high: "bổng" };
const ROLE: Record<string, string> = { GK: "Thủ môn", DF: "Hậu vệ", MF: "Tiền vệ", FW: "Tiền đạo" };
const SEEDS = [42, 123, 456, 789, 1024];

export default function PossessionPage() {
  const { matchId, possessionId } = useParams();
  const [model, setModel] = useState<ModelKey>("mpnn");
  const [seed, setSeed] = useState(789);
  const [method, setMethod] = useState<"occlusion" | "gnn_explainer">("occlusion");
  const [hover, setHover] = useState<number | null>(null);
  const tt = useTooltip();
  const pos = useApi<Possession>(`/api/possessions/${matchId}/${possessionId}`);
  const exp = useApi<Explanation>(`/api/possessions/${matchId}/${possessionId}/explain?model=${model}&seed=${seed}&method=${method}`);
  const match = useApi<MatchDetail>(`/api/matches/${matchId}`);

  const neighbors = useMemo(() => {
    const list = match.data?.possessions ?? [];
    const i = list.findIndex((p) => p.possession_id === Number(possessionId));
    return { prev: i > 0 ? list[i - 1] : null, next: i >= 0 && i < list.length - 1 ? list[i + 1] : null };
  }, [match.data, possessionId]);

  if (pos.error) return <main className="page"><ErrorBox msg={pos.error} /></main>;
  if (!pos.data) return <main className="page"><Loading what="pha bóng" /></main>;
  const p = pos.data, e = exp.data;
  const byK = new Map((e?.edges ?? []).map((x) => [x.k, x]));
  const maxScore = Math.max(1e-6, ...(e?.edges ?? []).map((x) => Math.max(0, x.score)));
  const node = (i: number) => p.nodes[i];
  const sel = p.probs.find((x) => x.model === model)!;
  const selSeed = sel.seeds.find((s) => s.seed === seed)!;
  const predicted = selSeed.predicted === 1;
  const correct = selSeed.predicted === p.label;
  const topEdge = e?.edges.length ? [...e.edges].sort((a, b) => a.rank - b.rank)[0] : null;
  const firstShot = p.shots[0];
  const last = p.edges[p.edges.length - 1];

  return (
    <main className="page">
      <div className="page-head">
        <span className="small"><Link to={`/tran-dau/${p.match.match_id}`}>← {p.match.home} {p.match.home_score} – {p.match.away_score} {p.match.away}</Link></span>
        <h1>{p.team} · phút {clock(p.minute, p.second)}</h1>
        <p>Pha kiểm soát bóng của {p.team} trước {p.opponent} (hiệp {p.period}, {pattern(p.play_pattern)}), gồm {p.edges.length} đường chuyền giữa {p.nodes.length} cầu thủ.</p>
        <div className="controls">
          {neighbors.prev && <Link className="badge" to={`/tran-dau/${p.match.match_id}/pha/${neighbors.prev.possession_id}`}>← Pha trước</Link>}
          {neighbors.next && <Link className="badge" to={`/tran-dau/${p.match.match_id}/pha/${neighbors.next.possession_id}`}>Pha sau →</Link>}
        </div>
      </div>

      <div className="grid split">
        <Card title="Đường đi của bóng" sub="Mỗi mũi tên là một đường chuyền, đánh số theo thứ tự. Mũi tên càng đậm và dày thì đường chuyền đó càng ảnh hưởng tới dự đoán của mô hình.">
          <Pitch>
            {p.edges.slice(0, -1).map((ed, i) => {
              const nx = p.edges[i + 1];
              return <line key={`c${ed.k}`} x1={ed.x2} y1={ed.y2} x2={nx.x1} y2={nx.y1} stroke="var(--text-3)" strokeWidth={0.3} strokeDasharray="0.8 0.9" />;
            })}
            {firstShot && last && <line x1={last.x2} y1={last.y2} x2={firstShot.x} y2={firstShot.y} stroke="var(--text-3)" strokeWidth={0.3} strokeDasharray="0.8 0.9" />}
            {p.edges.map((ed) => {
              const x = byK.get(ed.k);
              const w = x ? Math.max(0, x.score) / maxScore : 0;
              const top = x?.top ?? false, hot = hover === ed.k;
              const tip = (
                <div><b>Đường chuyền {ed.order}</b>: {node(ed.src).name} → {node(ed.dst).name}
                  <div>Chuyền {HEIGHT[ed.height]}</div>
                  {x && <div className="num">Bỏ đường chuyền này: xác suất {pct(x.prob_without)} ({signed(-x.delta * 100, 1)} điểm %)</div>}
                  {x && <div>Xếp hạng ảnh hưởng: {x.rank}/{p.edges.length}</div>}</div>
              );
              return (
                <g key={ed.k} onMouseMove={(ev) => { tt.show(ev, tip); setHover(ed.k); }} onMouseLeave={() => { tt.hide(); setHover(null); }}>
                  <line x1={ed.x1} y1={ed.y1} x2={ed.x2} y2={ed.y2} stroke="transparent" strokeWidth={4} />
                  <line x1={ed.x1} y1={ed.y1} x2={ed.x2} y2={ed.y2} stroke={top || hot ? "var(--pass)" : "var(--pass-muted)"} strokeWidth={hot ? 1.5 : 0.55 + 0.9 * w}
                    opacity={top || hot ? 1 : 0.85} strokeLinecap="round" markerEnd="url(#arr)" />
                  <circle cx={ed.x1} cy={ed.y1} r={1.9} fill={top || hot ? "var(--pass)" : "var(--surface)"} stroke={top || hot ? "var(--surface)" : "var(--pass-muted)"} strokeWidth={0.35} />
                  <text x={ed.x1} y={ed.y1 + 0.95} textAnchor="middle" style={{ fontSize: 2.5, fontWeight: 700, fill: top || hot ? "#fff" : "var(--text-2)" }}>{ed.order}</text>
                </g>
              );
            })}
            {p.shots.map((s, i) => (
              <g key={i} onMouseMove={(ev) => tt.show(ev, <div><b>Cú sút</b> của {s.player}<div>Phút {clock(s.minute, s.second)} · {outcome(s.outcome)}</div>{s.xg != null && <div className="num">xG {s.xg.toFixed(2)}</div>}<div className="muted">Mô hình không nhìn thấy cú sút này</div></div>)} onMouseLeave={tt.hide}>
                <line x1={s.x} y1={s.y} x2={120} y2={40} stroke="var(--critical)" strokeWidth={0.35} strokeDasharray="1 0.8" />
                <path d={`M${s.x},${s.y - 2} l0.6,1.3 1.4,0.2 -1,1 0.25,1.4 -1.25,-0.7 -1.25,0.7 0.25,-1.4 -1,-1 1.4,-0.2z`} fill="var(--critical)" stroke="var(--surface)" strokeWidth={0.25} />
              </g>
            ))}
          </Pitch>
          <div className="legend" style={{ marginTop: 8 }}>
            <span><svg width="26" height="10"><line x1="1" x2="24" y1="5" y2="5" stroke="var(--pass)" strokeWidth="3" /></svg>Đường chuyền ảnh hưởng nhất</span>
            <span><svg width="26" height="10"><line x1="1" x2="24" y1="5" y2="5" stroke="var(--pass-muted)" strokeWidth="2" /></svg>Đường chuyền khác</span>
            <span><svg width="26" height="10"><line x1="1" x2="24" y1="5" y2="5" stroke="var(--text-3)" strokeDasharray="3 3" /></svg>Dẫn bóng / bóng di chuyển</span>
            {p.shots.length > 0 && <span><svg width="14" height="12"><path d="M7,1 l1.6,3.4 3.7,0.5 -2.7,2.6 0.7,3.7 -3.3,-1.8 -3.3,1.8 0.7,-3.7 -2.7,-2.6 3.7,-0.5z" fill="var(--critical)" /></svg>Cú sút (mô hình không thấy)</span>}
          </div>
        </Card>

        <div className="grid" style={{ alignContent: "start" }}>
          <Card title="Mô hình nói gì?">
            <div style={{ display: "flex", alignItems: "baseline", gap: 12, flexWrap: "wrap" }}>
              <span className="big-prob num">{pct(selSeed.prob)}</span>
              <span className="muted">khả năng pha này kết thúc bằng cú sút</span>
            </div>
            <div className="prob-bar" style={{ margin: "14px 0 6px" }}><i style={{ width: `${selSeed.prob * 100}%` }} /><u style={{ left: `${selSeed.threshold * 100}%` }} /></div>
            <div className="small muted">Vạch đen: ngưỡng {pct(selSeed.threshold, 0)} của mô hình. Tỉ lệ nền trên La Liga: {pct(p.base_rate)} số pha có sút.</div>
            <dl className="kv" style={{ marginTop: 14 }}>
              <dt>Mô hình dự đoán</dt><dd><b>{predicted ? "Sẽ có sút" : "Không có sút"}</b></dd>
              <dt>Thực tế</dt><dd><b>{p.has_goal ? "Có sút và ghi bàn" : p.label ? "Có sút" : "Không có sút"}</b>{firstShot ? ` — ${firstShot.player}, ${outcome(firstShot.outcome)}` : ""}</dd>
              <dt>Đánh giá</dt><dd>{correct ? <span className="badge good">Dự đoán đúng</span> : p.label ? <span className="badge bad">Bỏ sót pha có sút</span> : <span className="badge bad">Báo nhầm</span>}</dd>
            </dl>
            <div className="controls" style={{ marginTop: 14 }}>
              <label className="field">Kiến trúc
                <select value={model} onChange={(ev) => setModel(ev.target.value as ModelKey)}>{MODEL_ORDER.map((k) => <option key={k} value={k}>{MODEL_LABEL[k]}</option>)}</select>
              </label>
              <label className="field">Seed huấn luyện
                <select value={seed} onChange={(ev) => setSeed(Number(ev.target.value))}>{SEEDS.map((s) => <option key={s} value={s}>{s}</option>)}</select>
              </label>
            </div>
          </Card>

          <Card title="Cả 20 mô hình có đồng ý không?" sub="Mỗi hàng là một kiến trúc: thanh là xác suất trung bình của 5 seed, số bên phải là bao nhiêu seed báo “sẽ có sút”.">
            {p.probs.map((r) => (
              <div key={r.model} style={{ display: "grid", gridTemplateColumns: "92px 1fr 96px", gap: 10, alignItems: "center", marginBottom: 9 }}
                onMouseMove={(ev) => tt.show(ev, <div><b>{r.label}</b>{r.seeds.map((s) => <div key={s.seed} className="num">seed {s.seed}: {pct(s.prob)} {s.predicted ? "→ báo có sút" : ""}</div>)}</div>)} onMouseLeave={tt.hide}>
                <span><i className="dot" style={{ background: MODEL_COLOR[r.model], marginRight: 6 }} />{r.label}</span>
                <div className="prob-bar"><i style={{ width: `${r.mean * 100}%`, background: MODEL_COLOR[r.model] }} /></div>
                <span className="num small" style={{ textAlign: "right" }}>{pct(r.mean)} · {r.votes}/5</span>
              </div>
            ))}
          </Card>
        </div>
      </div>

      <Card title="Vì sao mô hình dự đoán như vậy?"
        sub={method === "occlusion"
          ? "Phương pháp: lần lượt bỏ từng đường chuyền ra khỏi pha bóng rồi cho mô hình dự đoán lại. Xác suất tụt càng nhiều thì đường chuyền đó càng quan trọng với mô hình."
          : "Phương pháp: GNNExplainer tối ưu một mặt nạ trên các đường chuyền (điểm từ 0 đến 1) để giữ lại phần đồ thị quyết định dự đoán. Cột “khi bỏ đi” vẫn là phép thử bỏ từng đường chuyền để đối chiếu."}
        right={<Seg value={method} onChange={setMethod} options={[{ v: "occlusion", label: "Bỏ từng đường chuyền" }, { v: "gnn_explainer", label: "GNNExplainer" }]} />}>
        {exp.error ? <ErrorBox msg={exp.error} /> : !e ? <Loading what="lời giải thích" /> : !e.edges.length ? <div className="state">Pha bóng này không có đường chuyền nào trong đồ thị.</div> : (
          <>
            {topEdge && (
              <div className="verdict" style={{ marginBottom: 14 }}>
                {method === "occlusion" ? "Đường chuyền ảnh hưởng nhất là" : "GNNExplainer chấm điểm cao nhất cho đường chuyền"} <b>số {p.edges[topEdge.k].order}</b> ({node(p.edges[topEdge.k].src).name} → {node(p.edges[topEdge.k].dst).name}):
                nếu bỏ nó đi, xác suất có sút đổi từ {pct(e.prob)} thành {pct(topEdge.prob_without)}.
                {e.fidelity && <> Bỏ cả {e.fidelity.k} đường chuyền được chấm cao nhất thì còn {pct(e.fidelity.prob_without_top)}; chỉ giữ lại chúng thì mô hình cho {pct(e.fidelity.prob_only_top)}.</>}
              </div>
            )}
            <div className="grid g2">
              <div className="table-wrap">
                <table>
                  <thead><tr><th className="r">#</th><th>Đường chuyền</th><th>Kiểu</th><th>{method === "occlusion" ? "Xác suất giảm khi bỏ đi" : "Điểm GNNExplainer"}</th><th className="r">Xác suất khi bỏ đi</th></tr></thead>
                  <tbody>
                    {[...e.edges].sort((a, b) => a.rank - b.rank).map((x) => {
                      const ed = p.edges[x.k];
                      return (
                        <tr key={x.k} className={hover === x.k ? "sel" : ""} onMouseEnter={() => setHover(x.k)} onMouseLeave={() => setHover(null)}>
                          <td className="r">{ed.order}</td>
                          <td>{node(ed.src).name} → {node(ed.dst).name} {x.top && <span className="badge accent">Quan trọng</span>}</td>
                          <td className="muted">{HEIGHT[ed.height]}</td>
                          <td><span className="bar-cell" style={{ width: Math.max(2, (Math.max(0, x.score) / maxScore) * 56) }} /><span className="num">{method === "occlusion" ? `${signed(x.delta * 100, 1)} điểm %` : x.score.toFixed(2)}</span></td>
                          <td className="r">{pct(x.prob_without)}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
              <div className="table-wrap">
                <table>
                  <thead><tr><th>Cầu thủ</th><th>Vai trò</th><th className="r">Khi chuyền</th><th className="r">Khi nhận</th><th className="r">Tổng ảnh hưởng</th></tr></thead>
                  <tbody>
                    {e.players.map((pl) => (
                      <tr key={pl.idx}>
                        <td>{pl.name}</td><td className="muted">{ROLE[node(pl.idx).role]}</td>
                        <td className="r">{signed(pl.impact_as_passer * 100, 1)}</td><td className="r">{signed(pl.impact_as_receiver * 100, 1)}</td>
                        <td className="r"><b>{signed(pl.impact_total * 100, 1)}</b></td>
                      </tr>
                    ))}
                  </tbody>
                </table>
                <p className="small muted" style={{ marginTop: 8 }}>Ảnh hưởng của cầu thủ = tổng mức giảm xác suất (điểm %) của các đường chuyền mà cầu thủ đó chuyền đi hoặc nhận.</p>
              </div>
            </div>
            <p className="small muted" style={{ marginTop: 12 }}>
              Lời giải thích mô tả hành vi của mô hình {e.label} (seed {e.seed}), không phải quan hệ nhân quả trên sân. Giá trị âm nghĩa là bỏ đường chuyền đó lại làm xác suất tăng.
            </p>
          </>
        )}
      </Card>
      {tt.node}
    </main>
  );
}
