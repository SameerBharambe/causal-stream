import { defineConfig, loadEnv } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), "");
  const proxyTarget = env.VITE_OPS_PROXY_TARGET || "http://127.0.0.1:8001";
  const proxy = {
    "/ops-api": {
      target: proxyTarget,
      changeOrigin: true,
      rewrite: (path: string) => path.replace(/^\/ops-api/, ""),
    },
  };
  // Opt-in host allowlist for a specific dev/preview hostname (strict by default).
  const allowedHosts = (process.env.VITE_ALLOWED_HOSTS || env.VITE_ALLOWED_HOSTS || "")
    .split(",")
    .map((host) => host.trim())
    .filter(Boolean);
  const hostOptions = allowedHosts.length > 0 ? { allowedHosts } : {};
  return {
    plugins: [react()],
    build: {
      rollupOptions: {
        output: {
          manualChunks(id: string) {
            if (!id.includes("node_modules")) return undefined;
            if (id.includes("recharts") || id.includes("d3-")) return "charts";
            if (id.includes("react-dom") || id.includes("/react/") || id.includes("scheduler")) {
              return "react";
            }
            return "vendor";
          },
        },
      },
    },
    server: { host: "0.0.0.0", port: 5174, ...hostOptions, proxy },
    preview: { host: "0.0.0.0", port: 4174, ...hostOptions, proxy },
  };
});
