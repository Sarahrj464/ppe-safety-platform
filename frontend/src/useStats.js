import { useEffect, useState } from "react";

const API = import.meta.env.VITE_API_URL ?? "http://127.0.0.1:8000";
const EMPTY = { total: 0, by_type: {}, by_zone: {} };

export function useStats(scope, refreshKey = 0) {
  const [stats, setStats] = useState(EMPTY);

  useEffect(() => {
    let alive = true;

    async function load() {
      try {
        let url = `${API}/stats?scope=${scope}`;
        if (scope === "session") {
          const s = await fetch(`${API}/api/session`).then((r) => r.json());
          url += `&session_id=${encodeURIComponent(s.session_id ?? "")}`;
        }
        const res = await fetch(url);
        if (!res.ok) return;
        const data = await res.json();
        if (alive) setStats(data);
      } catch {
        /* ignore */
      }
    }

    load();
    const timer = setInterval(load, 2000);
    return () => {
      alive = false;
      clearInterval(timer);
    };
  }, [scope, refreshKey]);

  return stats;
}