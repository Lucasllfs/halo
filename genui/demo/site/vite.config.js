import { fileURLToPath } from "node:url";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// base "./": the build is served from a static HF Space under any path. examples.json lives one level up.
export default defineConfig({
  base: "./",
  plugins: [react()],
  server: { fs: { allow: [fileURLToPath(new URL("..", import.meta.url))] } },
  build: {
    chunkSizeWarningLimit: 4000,
    // OpenUI looks icons up by name; one chunk instead of one file per icon.
    rollupOptions: { output: { manualChunks: (id) => (id.includes("lucide-react/dist/esm/icons/") ? "icons" : undefined) } },
  },
});
