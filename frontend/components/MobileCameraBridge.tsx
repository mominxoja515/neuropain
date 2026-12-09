'use client';

import React, { useEffect, useMemo, useState } from 'react';
import { createPortal } from 'react-dom';
import {
  Camera,
  Check,
  CheckCircle2,
  Copy,
  FlipHorizontal,
  QrCode,
  Smartphone,
  Wifi,
  X,
} from 'lucide-react';
import type { Language, ThemeMode } from '@/types/diagnostic';
import { QRCodeSvg } from '@/lib/qrCodeSvg';

const BACKEND_HTTP = process.env.NEXT_PUBLIC_BACKEND_URL || 'http://localhost:8000';

/**
 * Desktop-side Hybrid WebRTC + WebSocket HD Frame Bridge Receiver.
 * Connects to `/ws/camera/{sessionId}?role=desktop`, negotiates P2P WebRTC `1080p` video
 * AND decodes binary JPEG relay frames onto a `captureStream(30)` canvas so `CameraScanner.tsx`
 * receives a standard live `MediaStream` regardless of router/NAT configuration!
 */
export class DesktopMobileBridgeReceiver {
  private ws: WebSocket | null = null;
  private pc: RTCPeerConnection | null = null;
  private relayCanvas: HTMLCanvasElement | null = null;
  private relayCtx: CanvasRenderingContext2D | null = null;
  private relayStream: MediaStream | null = null;
  private hasWebRtcTrack = false;
  private decodingFrame = false;
  private manuallyStopped = false;
  private reconnectTimer: number | null = null;
  public sessionId: string;

  constructor(
    sessionId: string,
    private callbacks: {
      onStreamReady: (stream: MediaStream, resolutionLabel: string) => void;
      onMobileDisconnected: () => void;
    }
  ) {
    this.sessionId = sessionId;
  }

  public start(wsHostIp?: string): void {
    this.stop();
    this.manuallyStopped = false;
    this.connectWs(wsHostIp);
  }

  private connectWs(wsHostIp?: string): void {
    if (typeof window === 'undefined' || this.manuallyStopped) return;

    const host =
      wsHostIp?.trim() ||
      (window.location.hostname && window.location.hostname !== 'localhost'
        ? window.location.hostname
        : 'localhost');
    const wsProto = window.location.protocol === 'https:' ? 'wss' : 'ws';
    const wsUrl = `${wsProto}://${host}:8000/ws/camera/${encodeURIComponent(
      this.sessionId
    )}?role=desktop`;

    const ws = new WebSocket(wsUrl);
    ws.binaryType = 'arraybuffer';
    this.ws = ws;

    ws.onclose = () => {
      if (!this.manuallyStopped && typeof window !== 'undefined') {
        this.reconnectTimer = window.setTimeout(() => this.connectWs(wsHostIp), 1200);
      }
    };

    ws.onmessage = async (ev) => {
      if (ev.data instanceof ArrayBuffer) {
        if (this.hasWebRtcTrack || this.decodingFrame) return;
        this.decodingFrame = true;
        try {
          const blob = new Blob([ev.data], { type: 'image/jpeg' });
          const bmp = await createImageBitmap(blob);
          this.drawRelayBitmap(bmp);
          bmp.close();
        } catch {
        } finally {
          this.decodingFrame = false;
        }
        return;
      }

      if (typeof ev.data === 'string') {
        try {
          const msg = JSON.parse(ev.data);
          if (msg.type === 'peer_status') {
            if (!msg.mobileConnected) {
              this.hasWebRtcTrack = false;
              this.callbacks.onMobileDisconnected();
            }
          } else if (msg.type === 'offer' && msg.sdp) {
            await this.handleWebRtcOffer(msg.sdp);
          } else if (msg.type === 'ice-candidate' && msg.candidate && this.pc) {
            try {
              await this.pc.addIceCandidate(new RTCIceCandidate(msg.candidate));
            } catch {}
          } else if (msg.type === 'frame_b64' && typeof msg.dataUrl === 'string') {
            if (!this.hasWebRtcTrack) {
              const img = new Image();
              img.onload = () => this.drawRelayImage(img);
              img.src = msg.dataUrl;
            }
          }
        } catch {}
      }
    };
  }

  private ensureRelayCanvas(w: number, h: number): void {
    if (!this.relayCanvas) {
      this.relayCanvas = document.createElement('canvas');
      this.relayCanvas.width = w;
      this.relayCanvas.height = h;
      this.relayCtx = this.relayCanvas.getContext('2d');
      if (typeof this.relayCanvas.captureStream === 'function') {
        this.relayStream = this.relayCanvas.captureStream(30);
        this.callbacks.onStreamReady(this.relayStream, `${w}x${h} HD`);
      }
    } else if (this.relayCanvas.width !== w || this.relayCanvas.height !== h) {
      this.relayCanvas.width = w;
      this.relayCanvas.height = h;
    }
  }

  private drawRelayBitmap(bmp: ImageBitmap): void {
    const w = bmp.width || 1280;
    const h = bmp.height || 720;
    const isFirst = !this.relayCanvas;
    if (!this.relayCanvas) {
      this.relayCanvas = document.createElement('canvas');
      this.relayCanvas.width = w;
      this.relayCanvas.height = h;
      this.relayCtx = this.relayCanvas.getContext('2d');
    } else if (this.relayCanvas.width !== w || this.relayCanvas.height !== h) {
      this.relayCanvas.width = w;
      this.relayCanvas.height = h;
    }
    this.relayCtx?.drawImage(bmp, 0, 0, w, h);
    if (isFirst && this.relayCanvas && typeof this.relayCanvas.captureStream === 'function') {
      this.relayStream = this.relayCanvas.captureStream(30);
      this.callbacks.onStreamReady(this.relayStream, `${w}x${h} HD`);
    }
  }

  private drawRelayImage(img: HTMLImageElement): void {
    const w = img.naturalWidth || 1280;
    const h = img.naturalHeight || 720;
    this.ensureRelayCanvas(w, h);
    this.relayCtx?.drawImage(img, 0, 0, w, h);
  }

  private async handleWebRtcOffer(sdp: RTCSessionDescriptionInit): Promise<void> {
    try {
      this.pc?.close();
      const pc = new RTCPeerConnection({
        iceServers: [{ urls: 'stun:stun.l.google.com:19302' }],
      });
      this.pc = pc;

      pc.onicecandidate = (e) => {
        if (e.candidate && this.ws?.readyState === WebSocket.OPEN) {
          this.ws.send(JSON.stringify({ type: 'ice-candidate', candidate: e.candidate }));
        }
      };

      pc.ontrack = (e) => {
        const stream = e.streams?.[0];
        if (stream) {
          this.hasWebRtcTrack = true;
          this.callbacks.onStreamReady(stream, '1080p WebRTC HD');
          if (this.ws?.readyState === WebSocket.OPEN) {
            this.ws.send(JSON.stringify({ type: 'webrtc_track_ready' }));
          }
        }
      };

      await pc.setRemoteDescription(new RTCSessionDescription(sdp));
      const answer = await pc.createAnswer();
      await pc.setLocalDescription(answer);
      if (this.ws?.readyState === WebSocket.OPEN) {
        this.ws.send(JSON.stringify({ type: 'answer', sdp: pc.localDescription }));
      }
    } catch {}
  }

  public requestMobileLensSwitch(): void {
    if (this.ws?.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify({ type: 'switch_lens' }));
    }
  }

  public stop(): void {
    this.manuallyStopped = true;
    if (this.reconnectTimer !== null && typeof window !== 'undefined') {
      window.clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
    this.hasWebRtcTrack = false;
    try {
      this.pc?.close();
    } catch {}
    this.pc = null;
    try {
      this.ws?.close();
    } catch {}
    this.ws = null;
    if (this.relayStream) {
      this.relayStream.getTracks().forEach((t) => t.stop());
      this.relayStream = null;
    }
    this.relayCanvas = null;
    this.relayCtx = null;
  }
}

interface MobileCameraModalProps {
  isOpen: boolean;
  sessionId: string;
  isConnected: boolean;
  resolutionLabel: string;
  lang: Language;
  theme: ThemeMode;
  onSwitchMobileLens: () => void;
  onDisconnectMobile: () => void;
  onClose: () => void;
}

const MODAL_COPY: Record<
  Language,
  {
    title: string;
    subtitle: string;
    step1: string;
    step2: string;
    step3: string;
    hostLabel: string;
    waitingBadge: string;
    connectedBadge: string;
    switchLensBtn: string;
    disconnectBtn: string;
    copyBtn: string;
    copiedBtn: string;
  }
> = {
  uz: {
    title: 'Telefon kamerasini ulash (1080p HD)',
    subtitle:
      'Telefon va noutbuk bitta Wi-Fi tarmog‘ida bo‘lishi kifoya — ilova o‘rnatmasdan QR kodni skanerlang.',
    step1: '1. Telefoningiz kamerasini ochib, quyidagi QR kodni skanerlang.',
    step2: '2. Ochilgan sahifada «Kamerani yoqish (1080p HD)» tugmasiga ruxsat bering.',
    step3: '3. Tasvir avtomatik ravishda ushbu diagnostika ekraniga ulanadi!',
    hostLabel: 'Wi-Fi (LAN) manzili:',
    waitingBadge: 'Telefon ulanishi kutilmoqda...',
    connectedBadge: 'Telefon HD kamerasi ulandi!',
    switchLensBtn: 'Old / Orqa kamera',
    disconnectBtn: 'Noutbuk kamerasiga qaytish',
    copyBtn: 'Nusxalash',
    copiedBtn: 'Nusxalandi',
  },
  ru: {
    title: 'Подключение камеры телефона (1080p HD)',
    subtitle:
      'Убедитесь, что телефон и ноутбук в одной сети Wi-Fi — отсканируйте QR-код без установки приложений.',
    step1: '1. Наведите камеру смартфона на QR-код ниже.',
    step2: '2. На открывшейся странице разрешите доступ к HD-камере.',
    step3: '3. Видео 1080p мгновенно передастся в сканер на компьютере!',
    hostLabel: 'Локальный адрес (LAN):',
    waitingBadge: 'Ожидание подключения смартфона...',
    connectedBadge: 'HD-камера смартфона активна!',
    switchLensBtn: 'Сменить камеру (Фронт/Тыл)',
    disconnectBtn: 'Вернуть веб-камеру ноутбука',
    copyBtn: 'Копировать',
    copiedBtn: 'Скопировано',
  },
  en: {
    title: 'Connect Wireless Phone Camera (1080p HD)',
    subtitle:
      'Keep your phone and computer on the same Wi-Fi network — scan the QR code with zero app install.',
    step1: '1. Point your smartphone camera at the QR code below.',
    step2: '2. Tap "Allow Camera (1080p HD)" in your mobile browser.',
    step3: '3. Live HD frames stream directly into the 8-stage diagnostic scanner!',
    hostLabel: 'Local Network (LAN) Host:',
    waitingBadge: 'Waiting for smartphone connection...',
    connectedBadge: 'Smartphone HD Camera Connected!',
    switchLensBtn: 'Flip Front / Back Lens',
    disconnectBtn: 'Switch Back to Laptop Webcam',
    copyBtn: 'Copy URL',
    copiedBtn: 'Copied',
  },
};

export default function MobileCameraBridgeModal({
  isOpen,
  sessionId,
  isConnected,
  resolutionLabel,
  lang,
  theme,
  onSwitchMobileLens,
  onDisconnectMobile,
  onClose,
}: MobileCameraModalProps) {
  const isDark = theme === 'dark';
  const copy = MODAL_COPY[lang];
  const [lanHost, setLanHost] = useState<string>('localhost:3000');
  const [httpsUrl, setHttpsUrl] = useState<string | null>(null);
  const [tunnelUrl, setTunnelUrl] = useState<string | null>(null);
  const [useHttpsMode, setUseHttpsMode] = useState<boolean>(true);
  const [copied, setCopied] = useState(false);
  const [portalMounted, setPortalMounted] = useState(false);

  useEffect(() => {
    setPortalMounted(true);
  }, []);

  useEffect(() => {
    if (!isOpen || typeof window === 'undefined') return;
    const currentPort = window.location.port || '3000';
    const currentHost = window.location.hostname;

    if (currentHost && currentHost !== 'localhost' && currentHost !== '127.0.0.1') {
      setLanHost(`${currentHost}:${currentPort}`);
    }

    fetch(`${BACKEND_HTTP}/api/mobile-url?session=${encodeURIComponent(sessionId)}`)
      .then((r) => r.json())
      .then((data) => {
        if (data?.lanIp && data.lanIp !== '127.0.0.1') {
          setLanHost(`${data.lanIp}:${currentPort}`);
        }
        if (data?.tunnelUrl) {
          setTunnelUrl(data.tunnelUrl);
        }
        if (data?.httpsCamUrl) {
          setHttpsUrl(data.httpsCamUrl);
        }
      })
      .catch(() => {
        fetch(`${BACKEND_HTTP}/api/network-info`)
          .then((r) => r.json())
          .then((data) => {
            if (data?.lanIp && data.lanIp !== '127.0.0.1') {
              setLanHost(`${data.lanIp}:${currentPort}`);
            }
          })
          .catch(() => {});
      });
  }, [isOpen, sessionId]);

  const mobileUrl = useMemo(() => {
    if (tunnelUrl) return tunnelUrl;
    const cleanIp = lanHost.replace(/^https?:\/\//, '').split(':')[0] || 'localhost';
    if (useHttpsMode && httpsUrl) {
      return `https://${cleanIp}:8443/mobile-cam?session=${encodeURIComponent(sessionId)}`;
    }
    const proto =
      typeof window !== 'undefined' && window.location.protocol === 'https:' ? 'https' : 'http';
    const cleanHost = lanHost.replace(/^https?:\/\//, '').replace(/\/+$/, '');
    return `${proto}://${cleanHost}/mobile-cam?session=${encodeURIComponent(sessionId)}`;
  }, [httpsUrl, lanHost, sessionId, tunnelUrl, useHttpsMode]);

  if (!isOpen || !portalMounted || typeof document === 'undefined') return null;

  return createPortal(
    <div
      onClick={onClose}
      className="fixed inset-0 z-[9999] flex items-center justify-center bg-black/75 p-4 backdrop-blur-sm"
    >
      <div
        onClick={(e) => e.stopPropagation()}
        className={`relative max-h-[92vh] w-full max-w-md overflow-y-auto rounded-2xl border p-5 shadow-2xl ${
          isDark
            ? 'border-slate-700 bg-slate-900 text-slate-100'
            : 'border-[#CBD5E1] bg-white text-[#0F172A]'
        }`}
      >
        <div className="mb-3 flex items-start justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-gradient-to-br from-[#0284C7] to-[#0D9488] text-white shadow">
              <Smartphone className="h-5 w-5" />
            </div>
            <div>
              <h3 className="text-sm font-extrabold">{copy.title}</h3>
              <p className={`text-[11px] ${isDark ? 'text-slate-400' : 'text-[#475569]'}`}>
                {copy.subtitle}
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            className={`rounded-lg p-1.5 transition ${
              isDark ? 'text-slate-400 hover:bg-slate-800' : 'text-slate-500 hover:bg-slate-100'
            }`}
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {/* QR Code Display */}
        <div className="my-3 flex flex-col items-center justify-center rounded-2xl border border-cyan-500/30 bg-slate-950/40 p-4">
          {httpsUrl && !tunnelUrl && (
            <div className="mb-2.5 inline-flex rounded-lg border border-slate-700 bg-slate-900 p-0.5 text-[10px] font-bold">
              <button
                type="button"
                onClick={() => setUseHttpsMode(true)}
                className={`rounded-md px-2.5 py-1 transition ${
                  useHttpsMode ? 'bg-[#0284C7] text-white' : 'text-slate-400 hover:text-white'
                }`}
              >
                HTTPS Tezkor (&lt;1s)
              </button>
              <button
                type="button"
                onClick={() => setUseHttpsMode(false)}
                className={`rounded-md px-2.5 py-1 transition ${
                  !useHttpsMode ? 'bg-[#0284C7] text-white' : 'text-slate-400 hover:text-white'
                }`}
              >
                HTTP :3000
              </button>
            </div>
          )}

          <div className="rounded-2xl bg-white p-2.5 shadow-lg">
            <QRCodeSvg value={mobileUrl} size={204} />
          </div>

          <div className="mt-3 flex items-center gap-2">
            {isConnected ? (
              <span className="inline-flex items-center gap-1.5 rounded-full bg-emerald-500/20 px-3 py-1 text-xs font-extrabold text-emerald-400">
                <CheckCircle2 className="h-3.5 w-3.5" />
                <span>
                  {copy.connectedBadge} ({resolutionLabel})
                </span>
              </span>
            ) : (
              <span className="inline-flex items-center gap-1.5 rounded-full bg-cyan-500/15 px-3 py-1 text-xs font-bold text-cyan-300">
                <Wifi className="h-3.5 w-3.5 animate-pulse" />
                <span>{copy.waitingBadge}</span>
              </span>
            )}
          </div>
        </div>

        {/* Editable LAN Host + Copyable URL */}
        <div className="mb-3 space-y-1.5">
          <label className="block text-[11px] font-bold opacity-80">{copy.hostLabel}</label>
          <div className="flex items-center gap-1.5">
            <input
              type="text"
              value={lanHost}
              onChange={(e) => setLanHost(e.target.value)}
              className={`min-w-0 flex-1 rounded-lg border px-2.5 py-1.5 font-mono text-xs font-semibold outline-none ${
                isDark
                  ? 'border-slate-700 bg-slate-950 text-cyan-300 focus:border-cyan-400'
                  : 'border-[#CBD5E1] bg-[#F8FAFC] text-[#0369A1] focus:border-[#0284C7]'
              }`}
            />
            <button
              type="button"
              onClick={() => {
                navigator.clipboard?.writeText(mobileUrl).catch(() => {});
                setCopied(true);
                setTimeout(() => setCopied(false), 1800);
              }}
              className={`flex items-center gap-1 rounded-lg border px-2.5 py-1.5 text-xs font-bold transition ${
                isDark
                  ? 'border-slate-700 bg-slate-800 text-slate-200 hover:bg-slate-700'
                  : 'border-[#CBD5E1] bg-[#F8FAFC] text-[#0F172A] hover:bg-[#E2E8F0]'
              }`}
            >
              {copied ? <Check className="h-3.5 w-3.5 text-emerald-400" /> : <Copy className="h-3.5 w-3.5" />}
              <span>{copied ? copy.copiedBtn : copy.copyBtn}</span>
            </button>
          </div>
          <p className="truncate font-mono text-[10px] opacity-65">{mobileUrl}</p>
        </div>

        {/* Quick 3-Step Guide */}
        <div
          className={`mb-4 space-y-1 rounded-xl border p-3 text-[11px] font-medium ${
            isDark
              ? 'border-slate-800 bg-slate-950/65 text-slate-300'
              : 'border-[#E2E8F0] bg-[#F8FAFC] text-[#334155]'
          }`}
        >
          <p>{copy.step1}</p>
          <p>{copy.step2}</p>
          <p>{copy.step3}</p>
        </div>

        <div className="flex flex-wrap items-center justify-end gap-2">
          {isConnected && (
            <>
              <button
                type="button"
                onClick={onSwitchMobileLens}
                className="flex items-center gap-1.5 rounded-xl border border-cyan-500/40 bg-cyan-500/15 px-3 py-2 text-xs font-bold text-cyan-300 transition hover:bg-cyan-500/25"
              >
                <FlipHorizontal className="h-3.5 w-3.5" />
                <span>{copy.switchLensBtn}</span>
              </button>
              <button
                type="button"
                onClick={() => {
                  onDisconnectMobile();
                  onClose();
                }}
                className="flex items-center gap-1.5 rounded-xl border border-rose-500/40 bg-rose-500/15 px-3 py-2 text-xs font-bold text-rose-300 transition hover:bg-rose-500/25"
              >
                <Camera className="h-3.5 w-3.5" />
                <span>{copy.disconnectBtn}</span>
              </button>
            </>
          )}
          <button
            type="button"
            onClick={onClose}
            className="flex items-center gap-1.5 rounded-xl bg-gradient-to-r from-[#0284C7] to-[#0D9488] px-4 py-2 text-xs font-extrabold text-white shadow transition hover:brightness-110"
          >
            <QrCode className="h-3.5 w-3.5" />
            <span>OK</span>
          </button>
        </div>
      </div>
    </div>,
    document.body
  );
}
