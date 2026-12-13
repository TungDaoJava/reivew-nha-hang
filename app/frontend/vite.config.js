import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// npm run dev: gọi /api sẽ chuyển sang backend FastAPI đang chạy ở cổng 8080
export default defineConfig({
  plugins: [react()],
  // host 127.0.0.1 để Windows không chỉ nghe IPv6 ::1; strictPort để cổng luôn là 5173
  server: {
    host: '127.0.0.1',
    port: 5173,
    strictPort: true,
    proxy: { '/api': 'http://127.0.0.1:8080' },
  },
})
