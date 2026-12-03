import { useState } from "react";
import Dashboard from "./Dashboard";
import Monitor from "./Monitor";

export default function App() {
  const [refreshKey, setRefreshKey] = useState(0);
  const [running, setRunning] = useState(false);
  return (
    <div className="app">
      <div className="topbar">
        <div className="brand"><div className="logo">🦺</div>PPE Safety Platform</div>
        <div className="live">System online</div>
      </div>
      <Monitor
        onNewEvent={() => setRefreshKey((k) => k + 1)}
        onRunningChange={setRunning}
        side={<Dashboard refreshKey={refreshKey} running={running} />}
      />
    </div>
  );
}