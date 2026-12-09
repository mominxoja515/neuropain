import type { Config } from 'tailwindcss';

const config: Config = {
  darkMode: 'class',
  content: [
    './app/**/*.{js,ts,jsx,tsx,mdx}',
    './components/**/*.{js,ts,jsx,tsx,mdx}',
    './lib/**/*.{js,ts,jsx,tsx,mdx}',
  ],
  theme: {
    extend: {
      colors: {
        medtech: {
          bg: '#060b14',
          panel: '#0d1526',
          border: '#1e2d4a',
          cyan: '#06b6d4',
          crimson: '#f43f5e',
          emerald: '#10b981',
          amber: '#f59e0b',
        },
        hospital: {
          bg: '#F4F7FB',
          panel: '#FFFFFF',
          border: '#CBD5E1',
          heading: '#0F172A',
          body: '#334155',
          teal: '#0D9488',
          blue: '#0284C7',
          emerald: '#16A34A',
          amber: '#D97706',
          crimson: '#DC2626',
        },
      },
      boxShadow: {
        hospital: '0 4px 20px rgba(15, 23, 42, 0.06)',
        'hospital-hover': '0 8px 28px rgba(15, 23, 42, 0.10)',
      },
      animation: {
        'pulse-slow': 'pulse 3s cubic-bezier(0.4, 0, 0.6, 1) infinite',
      },
    },
  },
  plugins: [],
};

export default config;
