import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
  '/api':        { target: 'http://localhost:8000', changeOrigin: true },
  '/live':       { target: 'http://localhost:8000', changeOrigin: true },
  '/snapshots':  { target: 'http://localhost:8000', changeOrigin: true },
  '/stats':      { target: 'http://localhost:8000', changeOrigin: true },
  '/violations': { target: 'http://localhost:8000', changeOrigin: true },
  '/detect':     { target: 'http://localhost:8000', changeOrigin: true },
},
  },
})