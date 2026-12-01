import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

export default defineConfig({
  plugins: [react(), tailwindcss()],
  build: {
    // Served as static files by the FastAPI AgentServer at app/client/dist.
    outDir: "dist",
    emptyOutDir: true,
  },
  server: {
    port: 5173,
    // `npm run dev` proxies to a locally running agent server so the UI can be
    // developed against real data: uv run start-server
    proxy: {
      "/api": "http://localhost:8000",
      "/invocations": "http://localhost:8000",
    },
  },
});
