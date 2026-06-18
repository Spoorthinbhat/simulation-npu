/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,ts,jsx,tsx}'],
  theme: {
    extend: {
      fontFamily: {
        mono: ['JetBrains Mono', 'Fira Code', 'monospace'],
      },
      colors: {
        npu: {
          active: '#10B981',
          stall: '#F59E0B',
          writeback: '#8B5CF6',
          idle: '#374151',
          dma: '#3B82F6',
          reset: '#6B7280',
          bg: '#0F172A',
          panel: '#1E293B',
          border: '#334155',
          text: '#E2E8F0',
          muted: '#64748B',
        },
      },
      animation: {
        pulse_fast: 'pulse 0.5s cubic-bezier(0.4, 0, 0.6, 1) infinite',
      },
    },
  },
  plugins: [],
}
