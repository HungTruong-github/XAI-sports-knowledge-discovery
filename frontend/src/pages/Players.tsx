import { useState } from "react";
import { Centrality, Overview, PlayerRow, Team, nf, signed, useApi } from "../api";
import { Card, ErrorBox, Loading } from "../components/ui";

const REF_LABEL: Record<string, string> = {
  xt_per_90: "xT / 90 phút (giá trị đe dọa tạo ra)", xA_per_90: "xA / 90 phút (kiến tạo kỳ vọng)",
  key_passes_per_90: "Đường chuyền quyết định / 90 phút", assists_per_90: "Kiến tạo / 90 phút",
};

export default function Players() {
  const [team, setTeam] = useState("");
  const [minPoss, setMinPoss] = useState(300);
  const teams = useApi<Team[]>("/api/teams");
  const ov = useApi<Overview>("/api/overview");
  const players = useApi<PlayerRow[]>(`/api/players?min_possessions=${minPoss}${team ? `&team_id=${team}` : ""}`);
  const cen = useApi<Centrality>("/api/centrality");
  const err = teams.error ?? players.error ?? cen.error ?? ov.error;
  if (err) return <main className="page"><ErrorBox msg={err} /></main>;
  if (!teams.data || !ov.data) return <main className="page"><Loading /></main>;
  const rows = players.data ?? [];
  const maxImp = Math.max(1e-6, ...rows.map((r) => r.impact_per_possession));
  const d = ov.data.default;

  return (
    <main className="page">
      <div className="page-head">
        <h1>Cầu thủ La Liga qua mắt mô hình</h1>
        <p>Mô hình không biết tên cầu thủ nào. Nhưng khi gộp lời giải thích của hàng chục nghìn pha bóng lại, ta thấy những ai thường tham gia vào các đường chuyền mà mô hình coi là quyết định.</p>
      </div>

      <Card title="Ảnh hưởng của cầu thủ lên dự đoán của mô hình"
        sub={<>Với mỗi đường chuyền, đo xem xác suất có sút giảm bao nhiêu khi bỏ đường chuyền đó ({d.label}, seed {d.seed}). Cộng dồn cho người chuyền và người nhận, rồi chia cho số pha bóng cầu thủ tham gia.</>}
        right={<div className="controls">
          <label className="field">Đội
            <select value={team} onChange={(e) => setTeam(e.target.value)}><option value="">Tất cả đội</option>{teams.data.map((t) => <option key={t.id} value={t.id}>{t.name}</option>)}</select>
          </label>
          <label className="field">Số pha bóng tối thiểu
            <select value={minPoss} onChange={(e) => setMinPoss(Number(e.target.value))}>{[100, 300, 600, 1000].map((v) => <option key={v} value={v}>{nf(v)}</option>)}</select>
          </label>
        </div>}>
        {!players.data ? <Loading what="bảng cầu thủ" /> : (
          <>
            <div className="table-wrap scroll">
              <table>
                <thead><tr><th className="r">#</th><th>Cầu thủ</th><th>Đội</th><th className="r">Pha bóng tham gia</th><th className="r">Chuyền</th><th className="r">Nhận</th><th className="r">Mỗi đường chuyền đi</th><th className="r">Mỗi lần nhận</th><th>Ảnh hưởng mỗi pha bóng</th></tr></thead>
                <tbody>
                  {rows.map((r, i) => (
                    <tr key={`${r.id}-${r.team_id}`}>
                      <td className="r muted">{i + 1}</td>
                      <td title={r.full_name}>{r.name}</td>
                      <td className="muted">{r.team}</td>
                      <td className="r">{nf(r.possessions)}</td>
                      <td className="r">{nf(r.passes_made)}</td>
                      <td className="r">{nf(r.passes_received)}</td>
                      <td className="r">{signed(r.impact_made_mean * 100, 2)}</td>
                      <td className="r">{signed(r.impact_recv_mean * 100, 2)}</td>
                      <td><span className="bar-cell" style={{ width: Math.max(2, (Math.max(0, r.impact_per_possession) / maxImp) * 90) }} /><span className="num">{signed(r.impact_per_possession * 100, 2)}</span></td>
                    </tr>
                  ))}
                  {!rows.length && <tr><td colSpan={9} className="muted">Không có cầu thủ nào đạt số pha bóng tối thiểu.</td></tr>}
                </tbody>
              </table>
            </div>
            <p className="small muted" style={{ marginTop: 10 }}>
              Đơn vị: điểm phần trăm xác suất có sút. {nf(rows.length)} cầu thủ. Đây là thống kê mô tả về hành vi của mô hình, mang tính khám phá: nó thiên về những cầu thủ hoạt động gần khung thành đối phương và không phải thước đo chất lượng cầu thủ.
            </p>
          </>
        )}
      </Card>

      {cen.data?.available && (
        <>
          <Card title="Hybrid Centrality trên La Liga"
            sub="Chỉ số kết hợp độ trung tâm trong mạng chuyền bóng (betweenness) với điểm quan trọng theo đường chuyền, với trọng số α = 0.70 đã cố định từ Ngoại hạng Anh. Bảng dưới kiểm tra chỉ số này có tương quan với các thước đo kiến tạo độc lập hay không.">
            <div className="table-wrap">
              <table>
                <thead><tr><th>Thước đo tham chiếu</th><th className="r">Hybrid Centrality (Spearman ρ)</th><th className="r">Chỉ betweenness</th><th className="r">Chỉ điểm đường chuyền</th><th className="r">Cải thiện so với betweenness</th><th className="r">ΔR² (KTC 95%)</th></tr></thead>
                <tbody>
                  {cen.data.metrics.map((m) => (
                    <tr key={String(m.metric)}>
                      <td>{REF_LABEL[String(m.metric)] ?? String(m.metric)}</td>
                      <td className="r"><b>{Number(m.hybrid_centrality_spearman).toFixed(3)}</b></td>
                      <td className="r">{Number(m.pure_centrality_spearman).toFixed(3)}</td>
                      <td className="r">{Number(m.pure_xai_spearman).toFixed(3)}</td>
                      <td className="r">{String(m.gain_over_centrality)}</td>
                      <td className="r">{Number(m.ols_delta_r2).toFixed(3)} {String(m.ols_delta_r2_ci_95)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <p className="small muted" style={{ marginTop: 10 }}>
              Lưu ý về phương pháp: trong phần này, điểm quan trọng theo đường chuyền dùng quy tắc “đường chuyền cuối cùng của pha bóng” (baseline đã qua kiểm định trong nghiên cứu), không gọi trực tiếp mô hình. Vì vậy bảng này đánh giá chỉ số Hybrid Centrality, không phải khả năng chuyển giao của mô hình.
            </p>
          </Card>
          <Card title="25 cầu thủ có Hybrid Centrality cao nhất" sub="Cầu thủ thi đấu từ 90 phút trở lên, không tính thủ môn.">
            <div className="table-wrap scroll">
              <table>
                <thead><tr><th className="r">#</th><th>Cầu thủ</th><th>Đội</th><th className="r">Phút thi đấu</th><th className="r">Hybrid Centrality</th><th className="r">Hạng betweenness</th><th className="r">Hạng điểm đường chuyền</th><th className="r">xT/90</th><th className="r">xA/90</th><th className="r">Chuyền quyết định/90</th></tr></thead>
                <tbody>
                  {cen.data.top_players.map((r, i) => (
                    <tr key={String(r.player_id)}>
                      <td className="r muted">{i + 1}</td><td>{String(r.player_name)}</td><td className="muted">{String(r.team_name)}</td>
                      <td className="r">{nf(Math.round(Number(r.minutes_played)))}</td>
                      <td className="r"><b>{Number(r.hybrid_centrality).toFixed(3)}</b></td>
                      <td className="r">{Number(r.rank_centrality).toFixed(3)}</td><td className="r">{Number(r.rank_xai).toFixed(3)}</td>
                      <td className="r">{Number(r.xt_per_90).toFixed(3)}</td><td className="r">{Number(r.xA_per_90).toFixed(3)}</td><td className="r">{Number(r.key_passes_per_90).toFixed(2)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Card>
        </>
      )}
    </main>
  );
}
