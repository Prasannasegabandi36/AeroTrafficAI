
export default function CarIllustration({ type }) {
  const colors = {
    detected: ["#2563eb", "#60a5fa", "#a5e3ff"],
    corrected: ["#16a34a", "#4ade80", "#bbf7d0"],
    review: ["#d97706", "#fbbf24", "#fef3c7"]
  };

  if (type === "speed") {
    return (
      <svg viewBox="0 0 150 90"
        className="car-art"
        aria-hidden="true">

        <path
          d="M19 75 A56 56 0 1 1 131 75"
          fill="#171329"
          stroke="#59418c"
          strokeWidth="10"
        />

        <path
          d="M19 75 A56 56 0 0 1 117 38"
          fill="none"
          stroke="#a78bfa"
          strokeWidth="10"
          strokeLinecap="round"
        />

        {Array.from({ length: 9 }, (_, i) => (
          <path
            key={i}
            d="M75 25 V34"
            stroke="#e9d5ff"
            strokeWidth="2"
            transform={`rotate(${-90 + i * 22.5} 75 75)`}
          />
        ))}

        <path
          d="M75 75 L112 34"
          stroke="#e9d5ff"
          strokeWidth="4"
          strokeLinecap="round"
        />

        <circle
          cx="75" cy="75" r="8"
          fill="#c4b5fd"
        />

        <path
          d="M78 39 L64 55 H75 L70 66 L89 47 H77 Z"
          fill="#a78bfa"
        />
      </svg>
    );
  }

  const [body, accent, glass] =
    colors[type] || colors.detected;

  return (
    <svg
      viewBox="0 0 150 90"
      className="car-art"
      aria-hidden="true"
    >

      <ellipse
        cx="75" cy="80"
        rx="63" ry="7"
        fill={accent}
        opacity=".18"
      />

      {/* Wheels */}
      <rect
        x="20" y="63"
        width="20" height="17"
        rx="4" fill="#080f1d"
      />

      <rect
        x="110" y="63"
        width="20" height="17"
        rx="4" fill="#080f1d"
      />

      {/* Car body */}
      <path
        d="M22 40 L36 17
           Q40 10 51 10 H99
           Q110 10 114 17
           L128 40 L138 49
           V68 H12 V49 Z"
        fill={body}
        stroke={accent}
        strokeWidth="2"
      />

      {/* Windshield */}
      <path
        d="M38 36 L48 18 H102 L112 36 Z"
        fill={glass}
      />

      {/* Mirrors */}
      <rect
        x="10" y="34"
        width="15" height="7"
        rx="3" fill={accent}
      />

      <rect
        x="125" y="34"
        width="15" height="7"
        rx="3" fill={accent}
      />

      {/* Headlights */}
      <rect
        x="19" y="45"
        width="27" height="11"
        rx="5" fill="#f8fafc"
      />

      <rect
        x="104" y="45"
        width="27" height="11"
        rx="5" fill="#f8fafc"
      />

      {/* Front grille */}
      <rect
        x="53" y="48"
        width="44" height="13"
        rx="3" fill="#101827"
      />

      <path
        d="M58 52 H92 M58 57 H92"
        stroke={accent}
        strokeWidth="1.5"
      />

      {/* Verification symbol */}
      {type === "corrected" && (
        <>
          <circle
            cx="119" cy="21" r="20"
            fill="#4ade80"
            stroke="#102f29"
            strokeWidth="3"
          />

          <path
            d="M109 21 L116 28 L129 14"
            stroke="#064e3b"
            strokeWidth="5"
            fill="none"
            strokeLinecap="round"
            strokeLinejoin="round"
          />
        </>
      )}

      {/* Warning symbol */}
      {type === "review" && (
        <>
          <path
            d="M119 1 L146 45 H92 Z"
            fill="#fbbf24"
            stroke="#352615"
            strokeWidth="3"
            strokeLinejoin="round"
          />

          <path
            d="M119 15 V29"
            stroke="#78350f"
            strokeWidth="5"
            strokeLinecap="round"
          />

          <circle
            cx="119" cy="36" r="2.5"
            fill="#78350f"
          />
        </>
      )}

    </svg>
  );
}
