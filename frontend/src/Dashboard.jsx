import { useState } from "react";
import {
  PieChart,
  Pie,
  Cell,
  Tooltip,
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
} from "recharts";
import { useStats } from "./useStats";

const COLORS = { "no-vest": "#f59e0b", "no-helmet": "#ef4444" };
const NAMES = { "no-vest": "No vest", "no-helmet": "No helmet" };
const tip = {
  background: "#111827",
  border: "1px solid #1f2937",
  color: "#e5e7eb",
};

export default function Dashboard({ refreshKey, running }) {
  const [scope, setScope] = useState("session");
  const live = useStats(scope, refreshKey);
  const idleSession = scope === "session" && !running;
  const stats = idleSession ? { total: 0, by_type: {}, by_zone: {} } : live;

  const byType = Object.entries(stats.by_type).map(([k, v]) => ({
    key: k,
    name: NAMES[k] || k,
    value: v,
  }));
  const byZone = Object.entries(stats.by_zone).map(([k, v]) => ({
    name: k,
    value: v,
  }));

  return (
    <>
      <div className="scope-row">
        <div className="scope-title">Overview</div>
        <div className="scope-toggle">
          <button
            className={scope === "session" ? "on" : ""}
            onClick={() => setScope("session")}
          >
            This video
          </button>
          <button
            className={scope === "all" ? "on" : ""}
            onClick={() => setScope("all")}
          >
            All time
          </button>
        </div>
      </div>
      {idleSession && (
        <div className="meta" style={{ marginBottom: 8 }}>
          Start a video to see live numbers.
        </div>
      )}
      <div className="kpis">
        <div className="card kpi">
          <div className="label">Total</div>
          <div className="value">{stats.total}</div>
        </div>
        <div className="card kpi amber">
          <div className="label">No vest</div>
          <div className="value">{stats.by_type["no-vest"] || 0}</div>
        </div>
        <div className="card kpi red">
          <div className="label">No helmet</div>
          <div className="value">{stats.by_type["no-helmet"] || 0}</div>
        </div>
        <div className="card kpi">
          <div className="label">Zones</div>
          <div className="value">{byZone.length}</div>
        </div>
      </div>

      <div className="card charts">
        <div>
          <div className="ctitle">By type</div>
          <div className="chartbox">
            <ResponsiveContainer>
              <PieChart>
                <Pie
                  data={byType}
                  dataKey="value"
                  nameKey="name"
                  innerRadius={32}
                  outerRadius={55}
                  paddingAngle={3}
                >
                  {byType.map((d) => (
                    <Cell
                      key={d.key}
                      fill={COLORS[d.key] || "#2563eb"}
                      stroke="none"
                    />
                  ))}
                </Pie>
                <Tooltip contentStyle={tip} />
              </PieChart>
            </ResponsiveContainer>
          </div>
        </div>
        <div>
          <div className="ctitle">By zone</div>
          <div className="chartbox">
            <ResponsiveContainer>
              <BarChart data={byZone}>
                <XAxis
                  dataKey="name"
                  tick={{ fill: "#94a3b8", fontSize: 11 }}
                />
                <YAxis
                  allowDecimals={false}
                  tick={{ fill: "#94a3b8", fontSize: 11 }}
                  width={24}
                />
                <Tooltip contentStyle={tip} cursor={{ fill: "#1f2937" }} />
                <Bar dataKey="value" fill="#2563eb" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>
    </>
  );
}
