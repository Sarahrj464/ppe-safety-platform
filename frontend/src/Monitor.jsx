import { useEffect, useRef, useState } from "react";

const API = import.meta.env.VITE_API_URL ?? "http://127.0.0.1:8000";
const LABELS = { "no-vest": "No safety vest", "no-helmet": "No helmet" };
const SEVERITY = { "no-helmet": "red", "no-vest": "amber" };

export default function Monitor({ onNewEvent, onRunningChange, side }) {
  const [file, setFile] = useState(null);
  const [zone, setZone] = useState("Zone A");
  const [streamUrl, setStreamUrl] = useState("");
  const [events, setEvents] = useState([]);
  const [busy, setBusy] = useState(false);
  const [loaded, setLoaded] = useState(false);
  const [error, setError] = useState("");
  const stage = useRef(null);
  const last = useRef("");
  const onNewRef = useRef(onNewEvent);
  const running = streamUrl !== "";

  useEffect(() => {
    onNewRef.current = onNewEvent;
  }, [onNewEvent]);

  useEffect(() => {
    onRunningChange?.(running);
  }, [running, onRunningChange]);

  // agar onLoad na chale to 6 second baad "Starting" overlay khud hat jaye
  useEffect(() => {
    if (!running) return;
    const id = setTimeout(() => setLoaded(true), 6000);
    return () => clearTimeout(id);
  }, [running, streamUrl]);

  const start = async () => {
    if (!file) return;
    setBusy(true);
    setError("");
    setEvents([]);
    setLoaded(false);
    last.current = "";
    try {
      const form = new FormData();
      form.append("file", file);
      const res = await fetch(`${API}/live/upload`, {
        method: "POST",
        body: form,
      });
      if (!res.ok) throw new Error(`Upload failed ${res.status}`);
      const { source } = await res.json();
      setStreamUrl(
        `${API}/live?source=${encodeURIComponent(source)}&zone=${encodeURIComponent(zone)}&loop=false&t=${Date.now()}`,
      );
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  };

  const stop = () => {
    setStreamUrl("");
    setLoaded(false);
  };

  const full = () =>
    stage.current &&
    stage.current.requestFullscreen &&
    stage.current.requestFullscreen();

  useEffect(() => {
    if (!running) return;
    const id = setInterval(async () => {
      try {
        const res = await fetch(`${API}/live/events`);
        if (!res.ok) return;
        const list = await res.json();
        if (!Array.isArray(list)) return;
        setEvents(list);
        const key = list[0] ? list[0].snapshot : "";
        if (key && key !== last.current) {
          last.current = key;
          onNewRef.current?.();
        }
      } catch {
        /* ignore */
      }
    }, 1000);
    return () => clearInterval(id);
  }, [running]);

  return (
    <div className="workspace">
      <div className="left">
        <div className="controls">
          <label className="filebox">
            {file ? `📹 ${file.name}` : "Click to choose a video (MP4)"}
            <input
              type="file"
              accept="video/*"
              disabled={running}
              onChange={(e) => setFile(e.target.files[0])}
            />
          </label>
          <select
            value={zone}
            onChange={(e) => setZone(e.target.value)}
            disabled={running}
          >
            {["Zone A", "Zone B", "Zone C", "Zone D"].map((z) => (
              <option key={z}>{z}</option>
            ))}
          </select>
          {!running ? (
            <button className="btn" onClick={start} disabled={!file || busy}>
              {busy ? "Uploading..." : "Start monitoring"}
            </button>
          ) : (
            <button className="btn stop" onClick={stop}>
              Stop
            </button>
          )}
          <button className="btn" onClick={full} disabled={!running}>
            Fullscreen
          </button>
        </div>
        {error && <div className="error">Error: {error}</div>}
        <div className="stage" ref={stage}>
          {running && (
            <div className="live-pill">
              <span className="dot" />
              LIVE · {zone}
            </div>
          )}
          {running && !loaded && (
            <div className="starting">
              Starting stream… analysing the first frames
            </div>
          )}
          {running ? (
            <img
              src={streamUrl}
              alt="live feed"
              onLoad={() => setLoaded(true)}
            />
          ) : (
            <div className="empty">
              Select a video and click "Start monitoring" to begin.
            </div>
          )}
        </div>
      </div>

      <div className="right">
        {side}
        <div className="card alerts">
          <h2>
            Live alerts <span className="meta">· this video</span>
          </h2>
          {events.length === 0 && (
            <div className="meta">
              No alerts yet. Violations will appear here.
            </div>
          )}
          {events.slice(0, 15).map((e) => (
            <div className="lm-item" key={e.snapshot}>
              <img src={`${API}/snapshots/${e.snapshot}`} alt="" />
              <div>
                <span
                  className={`badge ${SEVERITY[e.violation_type] || "amber"}`}
                >
                  {LABELS[e.violation_type] || e.violation_type}
                </span>
                <div className="meta" style={{ marginTop: 4 }}>
                  {e.time} | {Math.round(e.confidence * 100)}%
                </div>
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}