import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// The React app calls /api/...; Vite forwards those calls to FastAPI on port 8000.
const api = { "/api": "http://localhost:8000" };

export default defineConfig({
  plugins: [react()],
  server: { proxy: api },
  preview: { proxy: api },
});
