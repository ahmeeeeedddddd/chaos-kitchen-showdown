import { motion } from "framer-motion";
import { useEffect, useState } from "react";
import type { KitchenState } from "@/mock/mockEngine";
const c = (name: string) => `var(--${name})`;
const CELL = 106,
  X = 296,
  Y = 238;
function Counter({
  x,
  y,
  metal = false,
  children,
}: {
  x: number;
  y: number;
  metal?: boolean;
  children?: React.ReactNode;
}) {
  return (
    <g transform={`translate(${X + x * CELL},${Y + y * CELL})`}>
      <rect x="4" y="15" width="102" height="102" rx="9" fill={c("shadow")} />
      <rect
        x="0"
        y="7"
        width="103"
        height="99"
        rx="7"
        fill={c(metal ? "metal-edge" : "wood-edge")}
      />
      <rect
        width="103"
        height="91"
        rx="7"
        fill={c(metal ? "metal-top" : "wood-top")}
        stroke={c(metal ? "metal" : "wood")}
        strokeWidth="3"
      />
      {!metal && (
        <g stroke={c("wood-grain")} strokeWidth="1.5" opacity=".5">
          <path d="M8 14H95M8 39H95M8 65H95M8 83H95" />
          <path d="M25 14v25m45 0v26M40 65v18" />
        </g>
      )}
      <rect x="11" y="96" width="81" height="3" rx="2" fill={c(metal ? "metal" : "wood")} />
      {children}
    </g>
  );
}
function Ingredient({ kind, x, y }: { kind: string; x: number; y: number }) {
  if (kind === "tomato")
    return (
      <g transform={`translate(${x},${y})`}>
        <ellipse rx="13" ry="12" fill={c("tomato")} />
        <path d="M-8-9L0-5L7-12L2-10L0-16L-3-10Z" fill={c("lettuce")} />
        <ellipse cx="-5" cy="-4" rx="3" ry="2" fill={c("paper")} opacity=".5" />
      </g>
    );
  if (kind === "lettuce")
    return (
      <g transform={`translate(${x},${y})`} fill={c("lettuce")} stroke={c("success")}>
        <circle cx="-7" cy="-3" r="9" />
        <circle cx="6" cy="-5" r="11" />
        <circle cy="6" r="11" />
        <path d="M-7-6L1 12L7-10" fill="none" stroke={c("accent")} strokeWidth="2" />
      </g>
    );
  if (kind === "bread")
    return (
      <g transform={`translate(${x},${y}) rotate(-20)`}>
        <rect x="-12" y="-18" width="25" height="39" rx="10" fill={c("bread")} stroke={c("wood")} />
        <path d="M-7-7L5-3M-7 3L5 7" stroke={c("paper")} strokeWidth="3" />
      </g>
    );
  return (
    <g transform={`translate(${x},${y})`}>
      <path
        d="M-18 2C-20-17 4-20 15-9C29 6 9 19-8 13Z"
        fill={c("meat")}
        stroke={c("skin")}
        strokeWidth="3"
      />
      <path d="M-10-7Q0-1 10-7M-9 1L8 8" stroke={c("skin")} strokeWidth="2" fill="none" />
    </g>
  );
}
function Crate({ x, kind, label }: { x: number; kind: string; label: string }) {
  return (
    <Counter x={x} y={0}>
      <rect x="9" y="8" width="84" height="66" rx="5" fill={c("wood-edge")} />
      <rect x="14" y="13" width="74" height="52" rx="3" fill={c("wood")} />
      <Ingredient kind={kind} x={32} y={29} />
      <Ingredient kind={kind} x={66} y={31} />
      <Ingredient kind={kind} x={49} y={49} />
      <rect x="19" y="67" width="65" height="18" rx="3" fill={c("paper")} />
      <text x="51" y="80" textAnchor="middle" className="station-label" fontSize="8">
        {label}
      </text>
    </Counter>
  );
}
export function KitchenCanvas({
  state,
  heatmap,
  onClick,
}: {
  state: KitchenState;
  heatmap: boolean;
  onClick: () => void;
}) {
  const [mobile, setMobile] = useState(false);
  useEffect(() => {
    const media = window.matchMedia("(max-width:700px)");
    const sync = () => setMobile(media.matches);
    sync();
    media.addEventListener("change", sync);
    return () => media.removeEventListener("change", sync);
  }, []);
  const cooking = state.phase === 2 || state.phase === 3;
  return (
    <svg
      className="kitchen-scene"
      viewBox={mobile ? "240 -230 950 1700" : "0 50 1440 1000"}
      aria-label="Animated 8 by 6 kitchen simulation"
      onClick={onClick}
      role="img"
    >
      <defs>
        <pattern id="floor" width="212" height="212" patternUnits="userSpaceOnUse">
          <rect width="212" height="212" fill={c("floor-a")} />
          <path d="M0 0H106V106H0ZM106 106H212V212H106Z" fill={c("floor-b")} />
          <path
            d="M0 0H212V212H0ZM106 0V212M0 106H212"
            fill="none"
            stroke={c("tile-line")}
            strokeWidth="1"
            opacity=".25"
          />
        </pattern>
        <pattern id="walltiles" width="80" height="40" patternUnits="userSpaceOnUse">
          <rect width="80" height="40" fill={c("wall")} />
          <path d="M0 0H80V40H0Z" stroke={c("wall-line")} fill="none" />
        </pattern>
        <filter id="softshadow">
          <feDropShadow dx="0" dy="9" stdDeviation="7" floodColor={c("shadow")} />
        </filter>
      </defs>
      <rect width="1440" height="1000" fill="url(#floor)" />
      <rect x="245" y="170" width="950" height="647" rx="20" fill={c("shadow")} />
      <rect
        x="260"
        y="178"
        width="920"
        height="632"
        rx="15"
        fill="url(#walltiles)"
        stroke={c("wood-edge")}
        strokeWidth="8"
      />
      <rect
        x={X - 8}
        y={Y - 8}
        width={CELL * 8 + 16}
        height={CELL * 6 + 14}
        rx="8"
        fill="url(#floor)"
        stroke={c("wood")}
        strokeWidth="8"
      />
      <path d="M277 199H1161" stroke={c("wood-top")} strokeWidth="10" />
      <g opacity=".75">
        <path d="M384 169v-43m636 43v-43" stroke={c("metal-edge")} strokeWidth="4" />
        <path d="M348 172q36-54 72 0ZM984 172q36-54 72 0Z" fill={c("chef")} />
        <ellipse cx="384" cy="172" rx="36" ry="7" fill={c("bread")} />
        <ellipse cx="1020" cy="172" rx="36" ry="7" fill={c("bread")} />
      </g>
      <Crate x={0} kind="tomato" label="TOMATO" />
      <Crate x={1} kind="lettuce" label="LETTUCE" />
      <Crate x={2} kind="bread" label="BREAD" />
      <Crate x={3} kind="meat" label="MEAT" />
      <Counter x={4} y={0}>
        <rect x="12" y="15" width="78" height="51" rx="8" fill={c("metal-top")} />
        <ellipse cx="51" cy="40" rx="27" ry="17" fill={c("metal")} />
        <path d="M50 35V10q0-16 14-7v9" fill="none" stroke={c("metal-edge")} strokeWidth="5" />
        <circle cx="53" cy="44" r="4" fill={c("metal-edge")} />
        <text x="51" y="82" className="station-label" textAnchor="middle">
          WASH
        </text>
      </Counter>
      <Counter x={5} y={0}>
        <rect x="14" y="12" width="76" height="48" rx="5" fill={c("wood-edge")} />
        <rect x="19" y="16" width="66" height="40" rx="3" fill={c("bread")} />
        <Ingredient kind="tomato" x={43} y={38} />
        <motion.g
          animate={state.action === "chop" ? { rotate: [-10, 15, -10] } : { rotate: 0 }}
          transition={{ repeat: state.action === "chop" ? Infinity : 0, duration: 0.3 }}
          style={{ transformOrigin: "70px 40px" }}
        >
          <path d="M56 21L72 45L78 41L63 16Z" fill={c("metal-top")} />
          <path d="M64 16L55 3" stroke={c("pan")} strokeWidth="7" strokeLinecap="round" />
        </motion.g>
        <text x="51" y="82" textAnchor="middle" className="station-label">
          PREP
        </text>
      </Counter>
      <Counter x={6} y={0} metal>
        <rect x="10" y="10" width="82" height="67" rx="5" fill={c("metal")} />
        <path d="M16 18H85M16 25H85M16 32H85" stroke={c("metal-top")} strokeWidth="3" />
        <text x="51" y="85" className="station-label" textAnchor="middle">
          FRIDGE
        </text>
      </Counter>
      <Counter x={7} y={0}>
        <circle cx="52" cy="43" r="30" fill={c("metal-top")} />
        <circle cx="52" cy="43" r="24" fill={c("metal")} />
        <path d="M30 36H74M30 45H74" stroke={c("paper")} strokeWidth="4" />
        <path d="M44 22v41M59 22v41" stroke={c("paper")} strokeWidth="3" />
      </Counter>
      <Counter x={0} y={1}>
        <rect x="16" y="13" width="70" height="48" rx="6" fill={c("bread")} />
        <path d="M25 28L69 52" stroke={c("wood")} strokeWidth="2" />
        <Ingredient kind="lettuce" x={37} y={34} />
        <path d="M61 20L73 44L79 40L68 17Z" fill={c("metal-top")} />
        <text x="51" y="82" textAnchor="middle" className="station-label">
          CHOP
        </text>
      </Counter>
      <Counter x={0} y={2}>
        <rect x="21" y="25" width="60" height="46" rx="8" fill={c("metal")} />
        <path
          d="M30 28L24 5M43 27V1M58 27L66 4M71 30L83 11"
          stroke={c("metal-edge")}
          strokeWidth="5"
          strokeLinecap="round"
        />
        <path d="M24 6l-4-8m46 6l-2-8" stroke={c("metal-top")} strokeWidth="9" />
        <text x="51" y="84" textAnchor="middle" className="station-label">
          UTENSILS
        </text>
      </Counter>
      <Counter x={0} y={3}>
        <ellipse cx="51" cy="45" rx="30" ry="24" fill={c("wood-edge")} />
        <ellipse cx="51" cy="40" rx="29" ry="22" fill={c("metal-top")} />
        <Ingredient kind="lettuce" x={46} y={35} />
        <Ingredient kind="tomato" x={61} y={43} />
      </Counter>
      <Counter x={0} y={4}>
        <rect x="15" y="15" width="73" height="61" rx="7" fill={c("metal")} />
        <rect x="23" y="24" width="57" height="45" rx="4" fill={c("pan")} />
        <path d="M32 30H73" stroke={c("metal-top")} strokeWidth="4" />
      </Counter>
      <Counter x={7} y={1} metal>
        <circle cx="30" cy="30" r="16" fill={c("pan")} />
        <circle cx="74" cy="62" r="18" fill={c("pan")} />
        <circle cx="74" cy="62" r="11" fill={c("meat")} />
        <path d="M74 63L92 81" stroke={c("pan")} strokeWidth="9" strokeLinecap="round" />
      </Counter>
      <Counter x={7} y={2} metal>
        <rect x="7" y="9" width="88" height="65" rx="7" fill={c("metal")} />
        <circle cx="29" cy="29" r="15" fill={c("pan")} />
        <circle cx="73" cy="27" r="14" fill={c("pan")} />
        <circle cx="51" cy="57" r="24" fill={c("pan")} />
        <Ingredient kind="meat" x={51} y={56} />
        <path d="M69 69L89 86" stroke={c("pan")} strokeWidth="9" strokeLinecap="round" />
        <circle cx="15" cy="83" r="4" fill={c("tomato")} />
        <circle cx="29" cy="83" r="4" fill={c("pan")} />
        <text x="60" y="86" className="station-label" textAnchor="middle">
          COOK
        </text>
        <g
          className="steam"
          fill="none"
          stroke={c(state.burnt ? "pan" : "paper")}
          strokeWidth="5"
          strokeLinecap="round"
        >
          <path d="M42 40q-10-12 0-22q10-10 0-22M60 42q-8-14 2-24q10-10 0-22" />
        </g>
      </Counter>
      <Counter x={7} y={3} metal>
        <circle cx="52" cy="40" r="32" fill={c("metal-edge")} />
        <circle cx="52" cy="35" r="29" fill={c("metal-top")} />
        <ellipse cx="52" cy="35" rx="20" ry="15" fill={c("metal")} />
        <path d="M46 18V-3q0-12 12-12" stroke={c("metal-edge")} strokeWidth="5" fill="none" />
        <text x="51" y="84" textAnchor="middle" className="station-label">
          RINSE
        </text>
      </Counter>
      <Counter x={7} y={4}>
        <rect x="27" y="21" width="49" height="47" rx="7" fill={c("chef")} />
        <path d="M26 33H77M33 22v45M50 22v45M68 22v45" stroke={c("accent")} strokeWidth="3" />
        <text x="51" y="83" textAnchor="middle" className="station-label">
          TOWELS
        </text>
      </Counter>
      {[0, 1, 2, 3, 4, 5, 6, 7].map((x) => (
        <Counter key={x} x={x} y={5}>
          {x === 1 ? (
            <>
              <circle cx="50" cy="43" r="32" fill={c("metal")} />
              <circle cx="50" cy="37" r="31" fill={c("paper")} />
              <circle cx="50" cy="37" r="23" fill="none" stroke={c("metal-top")} strokeWidth="3" />
              <text x="51" y="82" textAnchor="middle" className="station-label">
                PLATE
              </text>
            </>
          ) : x === 5 ? (
            <>
              <rect x="17" y="13" width="67" height="54" rx="5" fill={c("chef")} />
              <path d="M27 25H73M27 35H66M27 45H70" stroke={c("paper")} strokeWidth="3" />
              <text x="51" y="82" textAnchor="middle" className="station-label">
                ORDERS
              </text>
            </>
          ) : null}
        </Counter>
      ))}
      <rect
        x={X + 2 * CELL + 7}
        y={Y + 5 * CELL - 5}
        width={CELL * 3 - 14}
        height="107"
        rx="8"
        fill={c("wood-edge")}
      />
      <rect
        x={X + 2 * CELL + 7}
        y={Y + 5 * CELL - 5}
        width={CELL * 3 - 14}
        height="83"
        rx="7"
        fill={c("wood-top")}
        stroke={c("wood")}
        strokeWidth="3"
      />
      <rect
        x={X + 2 * CELL + 38}
        y={Y + 5 * CELL + 45}
        width="235"
        height="25"
        rx="5"
        fill={c("chef")}
      />
      <text
        x={X + 3.5 * CELL}
        y={Y + 5 * CELL + 62}
        textAnchor="middle"
        fill={c("paper")}
        className="station-label"
        style={{ fill: c("paper") }}
      >
        ORDER UP!
      </text>
      <g opacity=".23" transform="translate(690,560)">
        <circle r="72" fill="none" stroke={c("chef")} strokeWidth="2" strokeDasharray="5 7" />
        <text
          textAnchor="middle"
          y="-6"
          fontFamily="var(--font-display)"
          fontSize="28"
          fill={c("chef")}
        >
          CHAOS
        </text>
        <text
          textAnchor="middle"
          y="17"
          fontFamily="var(--font-display)"
          fontSize="21"
          fill={c("chef")}
        >
          KITCHEN
        </text>
        <path d="M-18 32H18" stroke={c("chef")} strokeWidth="2" />
      </g>
      {heatmap &&
        Array.from({ length: 48 }, (_, i) => (
          <rect
            key={i}
            x={X + (i % 8) * CELL + 3}
            y={Y + Math.floor(i / 8) * CELL + 3}
            width="100"
            height="100"
            rx="6"
            fill={c("success")}
            opacity={0.08 + Math.abs(Math.sin(i + state.steps)) * 0.3}
          />
        ))}
      {state.orders.slice(0, 4).map((order, i) => {
        const ratio = order.patience / order.maxPatience;
        return (
          <g
            key={order.id}
            transform={`translate(${X + 2 * CELL + 45 + i * 82},${Y + 6 * CELL + 47})`}
          >
            <motion.g initial={{ opacity: 0, y: 15 }} animate={{ opacity: 1, y: 0 }}>
              <ellipse cy="26" rx="29" ry="9" fill={c("shadow")} />
              <path d="M-23 20Q-28-12 0-13Q28-12 23 20Z" fill={c(i % 2 ? "algo-b" : "primary")} />
              <circle cy="-21" r="22" fill={c("skin")} />
              <path
                d="M-22-22Q-20-52 10-43Q29-34 21-17Q10-31-22-22"
                fill={c(i % 2 ? "wood-edge" : "pan")}
              />
              <circle cx="-7" cy="-21" r="2" fill={c("ink")} />
              <circle cx="7" cy="-21" r="2" fill={c("ink")} />
              <path
                d={ratio > 0.6 ? "M-6-12Q0-6 6-12" : ratio > 0.3 ? "M-6-10H6" : "M-6-8Q0-15 6-8"}
                fill="none"
                stroke={c("ink")}
                strokeWidth="2"
              />
              <rect x="-28" y="36" width="56" height="5" rx="3" fill={c("metal")} />
              <rect
                x="-28"
                y="36"
                width={56 * ratio}
                height="5"
                rx="3"
                fill={c(ratio < 0.3 ? "primary" : "success")}
              />
              <text x="28" y="-45" fontSize="20">
                {ratio > 0.65 ? "😊" : ratio > 0.4 ? "😐" : ratio > 0.2 ? "😒" : "😡"}
              </text>
            </motion.g>
          </g>
        );
      })}
      {(state.chefs?.length ? state.chefs : [state.chef]).map((chef, idx) => (
        <motion.g
          key={idx}
          animate={{ x: X + chef.x * CELL + 53, y: Y + chef.y * CELL + 54 }}
          transition={{ type: "spring", stiffness: 110, damping: 20 }}
        >
          <ellipse cy="35" rx="33" ry="12" fill={c("shadow")} />
          <ellipse cx="-14" cy="29" rx="10" ry="8" fill={c("pan")} />
          <ellipse cx="14" cy="29" rx="10" ry="8" fill={c("pan")} />
          <path
            d="M-26 19Q-30-14 0-18Q30-14 26 19Q0 35-26 19"
            fill={c(idx === 0 ? "chef" : "chef-2")}
            stroke={c(idx === 0 ? "success" : "chef-2-edge")}
            strokeWidth="2"
          />
          <path d="M-15-6L-10 21H10L15-6" fill={c("paper")} />
          <circle cx="-30" cy="9" r="8" fill={c("skin")} />
          <circle cx="30" cy="9" r="8" fill={c("skin")} />
          <circle cy="-20" r="24" fill={c("skin")} />
          <ellipse cx="-21" cy="-18" rx="4" ry="6" fill={c("skin")} />
          <ellipse cx="21" cy="-18" rx="4" ry="6" fill={c("skin")} />
          <circle cx="-8" cy="-21" r="3" fill={c("ink")} />
          <circle cx="8" cy="-21" r="3" fill={c("ink")} />
          <path
            d="M-6-11Q0-6 6-11"
            fill="none"
            stroke={c("ink")}
            strokeWidth="2"
            strokeLinecap="round"
          />
          <path
            d="M-22-34Q-43-56-18-63Q-15-83 3-73Q28-79 29-59Q43-46 22-34"
            fill={c("paper")}
            stroke={c(idx === 0 ? "metal-top" : "chef-2")}
            strokeWidth="2"
          />
          <rect
            x="-23"
            y="-41"
            width="46"
            height="12"
            rx="4"
            fill={c("paper")}
            stroke={c(idx === 0 ? "metal-top" : "chef-2")}
          />
          {state.nChefs > 1 && (
            <text
              y="-48"
              textAnchor="middle"
              fontSize="13"
              fontWeight="900"
              fill={c(idx === 0 ? "chef" : "chef-2")}
            >
              {idx + 1}
            </text>
          )}
          {chef.held && (
            <g>
              <rect
                x="-22"
                y="-112"
                width="44"
                height="39"
                rx="12"
                fill={c("paper")}
                filter="url(#softshadow)"
              />
              <path d="M-5-73L0-67L5-73" fill={c("paper")} />
              <text y="-85" textAnchor="middle" fontSize="25">
                {chef.held}
              </text>
            </g>
          )}
          {idx === 0 && state.rewardPulse > 0 && (
            <motion.text
              key={state.steps}
              initial={{ y: -50, opacity: 1 }}
              animate={{ y: -130, opacity: 0 }}
              transition={{ duration: 1.8 }}
              textAnchor="middle"
              fill={c("success")}
              stroke={c("paper")}
              strokeWidth="1"
              fontSize="33"
              fontFamily="var(--font-display)"
            >
              +{Math.round(state.rewardPulse)}
            </motion.text>
          )}
        </motion.g>
      ))}
      {state.progress > 0 && (
        <g
          transform={`translate(${cooking ? X + 7 * CELL + 5 : X + 5 * CELL + 5},${cooking ? Y + 2 * CELL - 21 : Y - 22})`}
        >
          <rect width="90" height="10" rx="5" fill={c("paper")} />
          <rect
            x="2"
            y="2"
            width={0.86 * state.progress}
            height="6"
            rx="3"
            fill={c(cooking && state.cookAge > 2 ? "primary" : "success")}
          />
        </g>
      )}
      {state.burnt && (
        <motion.g animate={{ x: [0, 5, -5, 0] }} transition={{ repeat: 3, duration: 0.2 }}>
          <rect
            x={X + 7 * CELL}
            y={Y + 2 * CELL}
            width="106"
            height="106"
            rx="10"
            fill={c("primary")}
            opacity=".5"
          />
          <text
            x={X + 7 * CELL + 53}
            y={Y + 2 * CELL - 15}
            textAnchor="middle"
            fontSize="17"
            fontWeight="900"
            fill={c("primary")}
          >
            🔥 BURNT!
          </text>
        </motion.g>
      )}
      <g transform="translate(198,600)">
        <rect x="-15" y="25" width="40" height="30" rx="5" fill={c("wood")} />
        <g fill={c("lettuce")}>
          <ellipse rx="13" ry="32" transform="rotate(-35)" />
          <ellipse cx="12" rx="13" ry="36" transform="rotate(25)" />
          <ellipse cy="-15" rx="12" ry="35" />
        </g>
      </g>
      <g transform="translate(1230,440)">
        <rect x="-15" y="25" width="40" height="30" rx="5" fill={c("wood")} />
        <g fill={c("lettuce")}>
          <ellipse rx="13" ry="32" transform="rotate(-35)" />
          <ellipse cx="12" rx="13" ry="36" transform="rotate(25)" />
          <ellipse cy="-15" rx="12" ry="35" />
        </g>
      </g>
    </svg>
  );
}
