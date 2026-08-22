import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// https://vite.dev/config/
export default defineConfig({
  plugins: [react()],
  build: {
    rollupOptions: {
      output: {
        // Split heavy vendor libraries into separate chunks for better caching
        manualChunks: {
          'vendor-react':  ['react', 'react-dom'],
          'vendor-charts': ['chart.js', 'react-chartjs-2'],
          'vendor-map':    ['leaflet', 'react-leaflet'],
          'vendor-axios':  ['axios'],
        },
      },
    },
  },
})
