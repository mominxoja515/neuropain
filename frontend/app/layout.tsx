import type { Metadata } from 'next';
import './globals.css';

export const metadata: Metadata = {
  title: 'NeuroPain AI — All-in-One Autonomous Health & Pain Scanner',
  description:
    'Zero-friction 7-stage multi-modal MedTech diagnostic scanner across Pain & Limb Reflexes, CN VII Neurology, Vibra-Stress, rPPG Heart Rate, and Ocular Pupillometry with 1:1 3D Digital Twin.',
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en" suppressHydrationWarning>
      <body className="min-h-screen antialiased">{children}</body>
    </html>
  );
}
