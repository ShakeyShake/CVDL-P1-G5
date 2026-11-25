// Results gauge: a blue-ramp semicircle with the probability-weighted needle and the
// calibrated range band. Severity reads as depth of blue, not red/green.
export const STAGE_LABELS = ["1", "2", "3", "3 vertex", "4", "5", "6", "7"];
export const STAGE_COLORS = ["#C6E2F7", "#A6CFF0", "#86BBE8", "#67A6DD", "#4E92D1", "#357BC0", "#2463A3", "#164B82"];

export default function Gauge({ probs, rangeLo, rangeHi }) {
  const cx = 220, cy = 210, R = 150, W = 30, A0 = 180, seg = 180 / 8;
  const polar = (r, d) => {
    const a = (d * Math.PI) / 180;
    return [cx + r * Math.cos(a), cy - r * Math.sin(a)];
  };
  const arc = (r, a0, a1) => {
    const [x0, y0] = polar(r, a0);
    const [x1, y1] = polar(r, a1);
    return `M${x0} ${y0} A ${r} ${r} 0 ${Math.abs(a0 - a1) > 180 ? 1 : 0} 1 ${x1} ${y1}`;
  };
  const gi = probs.reduce((s, p, i) => s + p * i, 0);
  const [nx, ny] = polar(R - 6, A0 - (gi + 0.5) * seg);

  return (
    <svg viewBox="0 0 440 262">
      {STAGE_COLORS.map((c, i) => (
        <path key={i} d={arc(R, A0 - i * seg, A0 - (i + 1) * seg)} stroke={c} strokeWidth={W} fill="none" />
      ))}
      <path d={arc(R + W / 2 + 7, A0 - rangeLo * seg, A0 - (rangeHi + 1) * seg)} stroke="#1E5E9E" strokeWidth="5" fill="none" strokeLinecap="round" />
      {STAGE_LABELS.map((lab, i) => {
        const [x, y] = polar(R - W / 2 - 14, A0 - (i + 0.5) * seg);
        return (
          <text key={i} x={x} y={y + 4} fontSize="11" fill="#3a556f" textAnchor="middle">
            {i === 3 ? "3v" : lab}
          </text>
        );
      })}
      <circle cx={cx} cy={cy} r="9" fill="#15233a" />
      <line x1={cx} y1={cy} x2={nx} y2={ny} stroke="#15233a" strokeWidth="5" strokeLinecap="round" />
    </svg>
  );
}
