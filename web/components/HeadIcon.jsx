// Stylised top-view head showing a growing bald area, for the Norwood progression.
const HAIR = "#2a3f63";
const SKIN = "#f0ddcb";

export default function HeadIcon({ front = 6, crown = 0, hair = HAIR, skin = SKIN }) {
  const topY = 12;
  return (
    <svg viewBox="0 0 80 92" aria-hidden="true">
      <ellipse cx="40" cy="48" rx="30" ry="38" fill={hair} />
      <ellipse cx="9" cy="48" rx="3.5" ry="7" fill={hair} />
      <ellipse cx="71" cy="48" rx="3.5" ry="7" fill={hair} />
      <path
        d={`M22 ${topY} Q40 ${topY - 4} 58 ${topY} Q58 ${topY + front} 40 ${topY + front - 6} Q22 ${topY + front} 22 ${topY} Z`}
        fill={skin}
      />
      {crown > 0 && <circle cx="40" cy="62" r={crown} fill={skin} />}
    </svg>
  );
}

// Per-stage baldness parameters (index 0..7 = stages 1,2,3,3 vertex,4,5,6,7).
export const STAGE_SHAPE = [
  { front: 6, crown: 0 },
  { front: 12, crown: 0 },
  { front: 22, crown: 4 },
  { front: 10, crown: 16 },
  { front: 30, crown: 16 },
  { front: 40, crown: 22 },
  { front: 48, crown: 28 },
  { front: 58, crown: 34 },
];
